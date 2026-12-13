"""O teste do processador precisa de torch e sglang (a imagem GPU); fora dela, o pytest não o coleta."""
import importlib.util

collect_ignore = [] if importlib.util.find_spec("torch") and importlib.util.find_spec("sglang") else ["test_dry_proc.py"]
