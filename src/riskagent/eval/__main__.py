import sys

from riskagent.cli import main

raise SystemExit(main(["eval", *sys.argv[1:]]))
