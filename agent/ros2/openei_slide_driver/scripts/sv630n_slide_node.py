#!/usr/bin/env python3
"""Launch shim for the closed-core OpenEI SV630N slide node.

The ROS2 package, action definition, launch file, and configuration live in
``agent/assets`` for deployment. The node implementation lives in the closed
core package so deployment assets can be delivered without exposing OpenEI
driver implementation details.
"""

from core.execution.sv630n_slide_node import main


if __name__ == "__main__":
    main()
