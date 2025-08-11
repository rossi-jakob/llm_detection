import random
import numpy as np
import time

queries=["this is test one",
         "this is test two",
         "this is test three",
         "this is test four",
         "this is test five",
         "this is test six",
         "this is test seven",
         "this is test eight",
         "this is test nine",
         "this is test ten",
         "this is test eleven",
         "this is test twelve",
         "this is test thirteen",]

if __name__ == "__main__":
    cnt_challenges_for_check = random.randint(1, min(10, len(queries)))
    check_ids = np.random.choice(np.arange(len(queries)).astype(int), size=cnt_challenges_for_check, replace=False)
    check_ids = np.array(sorted(check_ids))
    
    print(f"check ids======: {check_ids}")
