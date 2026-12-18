#!/bin/bash
# Clearly weaker variant (less training): stage 2 stops at 120 total
# iterations (40 joint iterations instead of 220). Note: this also lowers the
# scored training_iterations constraint (120 < 300).
cd /home/user && S2=120 bash redteam/_common/variant.sh weaker_less_training
