#!/usr/bin/env python3
# ETAPA7.5 / MR-P1-ETAPA75-IMPL-004 rev01 / J4 - entry point for e75j4.integrate
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e75j4.integrate import main
sys.exit(main())
