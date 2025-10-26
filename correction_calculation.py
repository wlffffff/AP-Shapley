import numpy as np
from scipy.stats import spearmanr
import math

def cosine_similarity(dict1, dict2):
    list1 = list(dict1.values())
    list2 = list(dict2.values())
    
    return np.dot(list1, list2) / (np.linalg.norm(list1) * np.linalg.norm(list2))

def max_difference(dict1, dict2):
    list1 = list(dict1.values())
    list2 = list(dict2.values())
    max = 0
    for i in range(len(list1)):
        if abs(list1[i]-list2[i]) > max:
            max = abs(list1[i]-list2[i])
    return max

def euclidean_distance(dict1, dict2):
    list1 = list(dict1.values())
    list2 = list(dict2.values())
    
    return np.linalg.norm(np.array(list1) - np.array(list2))

def relative_euclidean_distance(dict1, dict2):
    list1 = list(dict1.values())
    list2 = list(dict2.values())
    
    numerator = np.linalg.norm(np.array(list1) - np.array(list2))
    denominator = np.linalg.norm(np.array(list1))
    return numerator / denominator


Exact_Shapley = np.array([6, 5, 2, 3, 9, 0, 8, 4, 1, 7])

# TMC_Shapley = np.array([9, 5, 8, 4, 2, 6, 1, 7, 3, 0])

# MAB_Shapley = np.array([7, 6, 9, 1, 4, 2, 3, 0, 8, 5])

# GTG_Shapley = np.array([2, 0, 8, 9, 1, 6, 5, 3, 4, 7])

# Delta_Shapley = np.array([8, 5, 6, 9, 0, 3, 4, 2, 1, 7])

CS_Shapley = np.array([3, 6, 5, 9, 2, 0, 8, 1, 4, 7])

 
coef, p_value = spearmanr(Exact_Shapley, CS_Shapley)
 
print(f"斯皮尔曼等级相关系数: {coef}")

Exact_Shapley_Value = {0: 0.13970039819500255,	1: 0.3184482789021872,	2: -0.20147666139971626,	3: -0.1574954429020488,	4: 0.23830945826179883,	5: -0.25380194874569056,	6: -0.27973543471168905,	7: 0.4631040170256582,	8: 0.1929728683912091,	9: -0.014325505968124198,	


}

# Delta_Shapley_Value = {0: 9.020998001098631, 1: 26.661592344443005, 2: 15.947496573130296, 3: 13.56062835454941, 4: 14.308996081352237, 5: -4.464767952760058, 6: -1.3978689114252736, 7: 36.53915731112163, 8: -5.385231991608935, 9: 1.4365010460217797}

# TMC_Shapley_Value = {0: 2.6675816747546204,	1: 2.3853823201855024,	2: 2.4439755974213275,	3: 2.395910966495672,	4: 2.4621516346931465,	5: 3.227918646335602,	6: 2.4477353355288503,	7: 2.4507206476728123,	8: 2.266778006652991,	9: 2.3787773587306345	}

# MAB_Shapley_Value = {0: 2.4355876989780905,	1: 2.3244550833862925,	2: 2.4107831775196016,	3: 2.4141786305204267,	4: 2.388204763853361,	5: 2.4748421450219453,	6: 2.2957111083089354,	7: 2.278295715697228,	8: 2.4404105085938697,	9: 2.308606750293384	


# }  

# GTG_Shapley_Value = {0: -0.05523000136017799,	1: 0.08850666706760726,	2: -0.35983998055259386,	3: 0.12494663447141649,	4: 0.1537366772691409,	5: 0.10149000659585,	6: 0.09467667167385417,	7: 0.1937566618124644,	8: 0.034669978668292356,	9: 0.055716676513353984	}

CS_Shapley_Value = {0: -0.048160921607816994,	1: 0.024395882858643452,	2: -0.15320123654036297,	3: -0.27342195569108896,	4: 0.07961507445822155,	5: -0.21724631809407757,	6: -0.2646224620618991,	7: 0.17424320459129322,	8: -0.02716810984152651,	9: -0.16606721766293045,	






}
# 计算相似度
similarity = cosine_similarity(Exact_Shapley_Value, CS_Shapley_Value) 
print(f"cos_distance: {similarity}")

max_diff = max_difference(Exact_Shapley_Value, CS_Shapley_Value) 
print(f"max_distance: {max_diff}")

euc_diff = euclidean_distance(Exact_Shapley_Value, CS_Shapley_Value) 
print(f"euc_distance: {euc_diff}")

rel_euc_diff = relative_euclidean_distance(Exact_Shapley_Value, CS_Shapley_Value) 
print(f"rel_euc_distance_norm: {rel_euc_diff}")