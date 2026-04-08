try:
    import scanpy
    import scvelo
    import cellrank
    print("OK")
except ImportError as e:
    print(f"Import failed: {e}")
