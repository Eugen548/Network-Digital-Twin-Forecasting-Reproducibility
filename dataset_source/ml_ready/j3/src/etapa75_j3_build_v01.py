#!/usr/bin/env python3
# ETAPA7.5 / MR-P1-ETAPA75-IMPL-003 rev01 / J3 - ML-ready builder entry point (package e75j3)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e75j3.build import main
sys.exit(main())
