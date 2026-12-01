"""The tests read an invented stand-in for PhotoPrism's rules.yml (tests/photoprism-rules.yml): the repo doesn't ship
the real one (D38), and no test may depend on its content."""
import os
from classifier import rules

rules.PP_RULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photoprism-rules.yml")
