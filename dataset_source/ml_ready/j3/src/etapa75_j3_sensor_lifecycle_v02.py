#!/usr/bin/env python3
# ETAPA7.5 / MR-P1-ETAPA75-IMPL-003 rev01 / J3 - sensor lifecycle derivation + D3 vprod point check (READ_ONLY)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e75j3.lifecycle import main
sys.exit(main())
