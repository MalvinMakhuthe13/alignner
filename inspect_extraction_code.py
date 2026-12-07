import inspect
import src.sfm as sfm

print("\n=== VIEW CLASS ===")
for name, obj in vars(sfm).items():
    if inspect.isclass(obj) and "View" in name:
        print("\nCLASS:", name)
        try:
            print(inspect.getsource(obj))
        except Exception as e:
            print("Could not inspect:", e)

print("\n=== EXTRACTION METHODS ===")
for name, obj in vars(sfm.IncrementalSfM).items():
    if callable(obj) and any(word in name.lower() for word in
                             ["extract", "feature", "sift", "match"]):
        print("\nMETHOD:", name)
        try:
            print(inspect.getsource(obj))
        except Exception as e:
            print("Could not inspect:", e)
