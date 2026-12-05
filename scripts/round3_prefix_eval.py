"""Use A2 direct generation with the single-L4 PEFT cache compatibility fix."""
from round2_minidev import main
from round3_prefix_model import enable_single_gpu_cache

if __name__ == "__main__":
    enable_single_gpu_cache()
    main()
