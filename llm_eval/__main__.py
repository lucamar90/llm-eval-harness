"""Enable ``python -m llm_eval ...`` without installing the package."""

from .cli import main

raise SystemExit(main())
