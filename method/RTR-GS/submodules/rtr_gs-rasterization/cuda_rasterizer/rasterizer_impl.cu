/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include "rasterizer_impl.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "forward.h"
#include "backward.h"

// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all Gaussians that pass it.
__global__ void checkFrustum(int P,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool* present)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 p_view;
	present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix, false, p_view);
}

// Generates one key/value pair for all Gaussian / tile overlaps. 
// Run once per Gaussian (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	uint32_t total_rendered,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Generate no key/value pair for invisible Gaussians
	if (radii[idx] > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min, rect_max;

		getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);
		if (rect_max.x <= rect_min.x || rect_max.y <= rect_min.y)
			return;

		// For each tile that the bounding rect overlaps, emit a 
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the Gaussian. Sorting the values 
		// with this key yields Gaussian IDs in a list, such that they
		// are first sorted by tile and then by depth. 
		for (int y = rect_min.y; y < rect_max.y; y++)
		{
			for (int x = rect_min.x; x < rect_max.x; x++)
			{
				if (off >= total_rendered)
					return;
				uint64_t key = y * grid.x + x;  //tile_id
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

__global__ void initializeDuplicateKeys(
	int L,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	uint32_t invalid_tile)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	uint64_t key = invalid_tile;
	key <<= 32;
	key |= 0xffffffffu;
	gaussian_keys_unsorted[idx] = key;
	gaussian_values_unsorted[idx] = 0;
}

// Optimizer steps can occasionally create a degenerate projected footprint in
// the reduced smoke setting. The valid range for a Gaussian is at most every
// tile in the current image; anything outside that range is not a meaningful
// splat and must be removed before the prefix sum sizes binning buffers.
__global__ void sanitizeTileCounts(
	int P,
	uint32_t* tiles_touched,
	int* radii,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	const uint32_t max_touched = grid.x * grid.y;
	if (radii[idx] <= 0 || tiles_touched[idx] == 0)
	{
		radii[idx] = 0;
		tiles_touched[idx] = 0;
		return;
	}

	if (tiles_touched[idx] > max_touched)
	{
		radii[idx] = 0;
		tiles_touched[idx] = 0;
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) Gaussian ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges, uint32_t num_tiles)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	uint32_t prevtile = num_tiles;
	if (idx > 0)
		prevtile = point_list_keys[idx - 1] >> 32;

	if (currtile >= num_tiles)
	{
		if (prevtile < num_tiles)
			ranges[prevtile].y = idx;
		return;
	}

	if (idx == 0 || prevtile >= num_tiles)
		ranges[currtile].x = idx;
	else if (currtile != prevtile)
	{
		ranges[prevtile].y = idx;
		ranges[currtile].x = idx;
	}

	if (idx == L - 1)
		ranges[currtile].y = L;
}

// Mark Gaussians as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)
{
	checkFrustum << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		viewmatrix, projmatrix,
		present);
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.cov3DInverse, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	obtain(chunk, img.accum_alpha, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	obtain(chunk, img.ranges, N, 128);
	return img;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	return binning;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forward(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	const int P, const int S, int D, int M,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* features,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const float cx, const float cy,
	const bool prefiltered,
	const bool computer_pseudo_normal,
	float* out_color,
	float* out_opacity,
	float* out_depth,
	float* out_feature,
	float* out_normal,
	float* out_surface_xyz,
	float* out_weights,
    int* radii,
	bool debug)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		tile_grid,
		geomState.tiles_touched,
		prefiltered
	), debug)

	sanitizeTileCounts << <(P + 255) / 256, 256 >> > (
		P,
		geomState.tiles_touched,
		radii,
		tile_grid)
	CHECK_CUDA(, debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers.
	// point_offsets is uint32_t; copy it as unsigned so corrupt prefix sums report
	// accurately instead of wrapping through a signed int.
	uint32_t num_rendered_u32 = 0;
	CHECK_CUDA(cudaMemcpy(&num_rendered_u32, geomState.point_offsets + P - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost), debug);
	size_t num_rendered_size = static_cast<size_t>(num_rendered_u32);
	size_t max_rendered = static_cast<size_t>(P) * static_cast<size_t>(tile_grid.x) * static_cast<size_t>(tile_grid.y);
	if (num_rendered_size > max_rendered)
	{
		std::vector<uint32_t> touched(P);
		std::vector<uint32_t> offsets(P);
		CHECK_CUDA(cudaMemcpy(touched.data(), geomState.tiles_touched, P * sizeof(uint32_t), cudaMemcpyDeviceToHost), debug);
		CHECK_CUDA(cudaMemcpy(offsets.data(), geomState.point_offsets, P * sizeof(uint32_t), cudaMemcpyDeviceToHost), debug);

		const uint64_t max_touched = static_cast<uint64_t>(tile_grid.x) * static_cast<uint64_t>(tile_grid.y);
		uint64_t touched_sum = 0;
		uint32_t touched_max = 0;
		uint32_t offset_max = 0;
		int first_bad_touched = -1;
		int first_bad_offset = -1;
		for (int i = 0; i < P; ++i)
		{
			touched_sum += static_cast<uint64_t>(touched[i]);
			touched_max = std::max(touched_max, touched[i]);
			offset_max = std::max(offset_max, offsets[i]);
			if (first_bad_touched < 0 && static_cast<uint64_t>(touched[i]) > max_touched)
				first_bad_touched = i;
			if (first_bad_offset < 0 && static_cast<size_t>(offsets[i]) > max_rendered)
				first_bad_offset = i;
		}

		if (first_bad_touched < 0 && touched_sum <= max_rendered)
		{
			uint64_t running = 0;
			for (int i = 0; i < P; ++i)
			{
				running += static_cast<uint64_t>(touched[i]);
				offsets[i] = static_cast<uint32_t>(running);
			}
			CHECK_CUDA(cudaMemcpy(geomState.point_offsets, offsets.data(), P * sizeof(uint32_t), cudaMemcpyHostToDevice), debug);
			num_rendered_size = static_cast<size_t>(running);
			std::cerr << "Recovered rasterizer prefix scan on host"
				<< ": original_num_rendered=" << num_rendered_u32
				<< ", repaired_num_rendered=" << num_rendered_size
				<< ", P=" << P
				<< ", tile_grid=(" << tile_grid.x << "," << tile_grid.y << ")"
				<< ", touched_max=" << touched_max
				<< ", corrupt_offset_max=" << offset_max
				<< ", first_bad_offset=" << first_bad_offset
				<< std::endl;
		}
		else
		{
			std::ostringstream oss;
			oss << "Invalid rasterizer duplicate count from preprocessing"
				<< ": num_rendered=" << num_rendered_size
				<< ", max_rendered=" << max_rendered
				<< ", P=" << P
				<< ", tile_grid=(" << tile_grid.x << "," << tile_grid.y << ")"
				<< ", touched_sum=" << touched_sum
				<< ", touched_max=" << touched_max
				<< ", first_bad_touched=" << first_bad_touched
				<< ", offset_max=" << offset_max
				<< ", first_bad_offset=" << first_bad_offset;
			throw std::runtime_error(oss.str());
		}
	}
	int num_rendered = static_cast<int>(num_rendered_size);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	if (num_rendered > 0)
		initializeDuplicateKeys << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys_unsorted,
			binningState.point_list_unsorted,
			tile_grid.x * tile_grid.y);
	CHECK_CUDA(, debug)

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding dublicated Gaussian indices to be sorted
	duplicateWithKeys << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		static_cast<uint32_t>(num_rendered),
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges,
			tile_grid.x * tile_grid.y);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	const float* colors_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::render(
			tile_grid, block,
			imgState.ranges,
			binningState.point_list,
			P, S, width, height,
		geomState.means2D,
		geomState.depths,
        features,
		colors_ptr,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		background,
		out_color,
        out_opacity,
		out_depth,
		out_feature,
		out_weights
		), debug)

    if (computer_pseudo_normal){
        CHECK_CUDA(FORWARD::render_xyz(
            tile_grid, block,
            width, height,
            viewmatrix,
            focal_x, focal_y,
            cx, cy,
            tan_fovx, tan_fovy,
            out_opacity,
            out_depth,
            out_normal,
            out_surface_xyz
            ), debug)
        CHECK_CUDA(FORWARD::render_pseudo_normal(
            tile_grid, block,
            width, height,
            viewmatrix,
            focal_x, focal_y,
            cx, cy,
            tan_fovx, tan_fovy,
            out_opacity,
            out_depth,
            out_normal,
            out_surface_xyz
            ), debug)
    }

	return num_rendered;
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
	const int P, int S, int D, int M, int R,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* features,
	const float* colors_precomp,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* campos,
	const float tan_fovx, float tan_fovy,
	const int* radii,
	char* geom_buffer,
	char* binning_buffer,
	char* img_buffer,
	const float* dL_dpix,
	const float* dL_dpix_o,
	const float* dL_dpix_d,
	const float* dL_dpix_f,
	float* dL_dmean2D,
	float* dL_dconic,
	float* dL_dopacity,
	float* dL_dcolor,
	float* dL_dfeature,
	float* dL_dmean3D,
	float* dL_dcov3D,
	float* dL_dsh,
	float* dL_dscale,
	float* dL_drot,
	bool backward_geometry,
	bool debug)
{
	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, width * height);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Compute loss gradients w.r.t. 2D mean position, conic matrix,
	// opacity and RGB of Gaussians from per-pixel loss gradients.
	// If we were given precomputed colors and not SHs, use them.
	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;
	CHECK_CUDA(BACKWARD::render(
		tile_grid,
		block,
		imgState.ranges,
		binningState.point_list,
		P, S, width, height,
		background,
		geomState.means2D,
		geomState.depths,
		geomState.conic_opacity,
		color_ptr,
		features,
		imgState.accum_alpha,
		imgState.n_contrib,
		dL_dpix,
		dL_dpix_o,
        dL_dpix_d,
        dL_dpix_f,
		(float3*)dL_dmean2D,
		(float4*)dL_dconic,
		dL_dopacity,
		dL_dcolor,
		dL_dfeature,
		backward_geometry), debug)

	// Take care of the rest of preprocessing. Was the precomputed covariance
	// given to us or a scales/rot pair? If precomputed, pass that. If not,
	// use the one we computed ourselves.
	const float* cov3D_ptr = (cov3D_precomp != nullptr) ? cov3D_precomp : geomState.cov3D;
	CHECK_CUDA(BACKWARD::preprocess(P, D, M,
		(float3*)means3D,
		radii,
		shs,
		geomState.clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		cov3D_ptr,
		viewmatrix,
		projmatrix,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		(glm::vec3*)campos,
		(float3*)dL_dmean2D,
		dL_dconic,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		(glm::vec3*)dL_dscale,
		(glm::vec4*)dL_drot), debug)
}
