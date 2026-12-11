"""List split adapter archive parts on Colab."""
import glob

print("PARTS:" + " ".join(sorted(glob.glob("/content/part_*"))), flush=True)
