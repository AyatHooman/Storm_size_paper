"""Run the additional analyses from start to finish. Stage 2 will be added here."""
import time
import stage1

start = time.time()
stage1.main()
print(f'Stage 1 finished in {time.time() - start:.0f} s. See results/ and figures/.')
