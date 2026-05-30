import sys
import traceback

try:
    print("Testing pipeline...")
    from transformers import pipelines
    print(pipelines.SUPPORTED_TASKS.keys())
except Exception as e:
    print(e)
    traceback.print_exc()
