# DeepKeyStego
The pytorch implement of paper "DeepKeyStego: Protecting Communication by Key-dependent Steganography with Deep Networks"

# Quickstart
* Configure the environment
```
Python=3.7
Pytorch=1.2.0
Others are the latest version
```
* Change `args.type='symmeric or asymmeric'` to define the implement mode and `args.secret_len=1024 or 8192` to define the secret message length.

# Results

## ImageNet (top:origin; below:stego)

### symmetric

<img src="results/symmetric.png">

### asymmetric

<img src="results/asymmetric.png">

## Boss (top:origin; below:stego)

### symmetric

<img src="BOSSdata/results/symmetric.png">

### asymmetric

<img src="BOSSdata/results/asymmetric.png">

## Correction to Table I and Figure 6

We identified errors in the presentation of the qualitative examples, where three pairs of images were duplicated. We sincerely apologize for this oversight.

- In **Table I** (p. 1942), the symmetric and asymmetric columns in the sailboat row show the same stego image (columns 2 and 5) and the same 1× difference map (columns 3 and 6).
- In **Figure 6** (p. 1943), panel (b), labeled S-UNIWARD, repeats the cover image from panel (a).

Table I and Figure 6 serve only as qualitative illustrations. We regenerated both comparisons at 0.5 bits per pixel using retrained DeepKeyStego models. The new examples support the original observation that the stego images shown closely resemble their corresponding cover images. 

<details>
<summary><strong>View the replacement images and their sources</strong></summary>

### Table I

![House and sailboat examples with separate symmetric and asymmetric stego images and their 1× and 5× difference maps](results/erratum/table-i.png)

We used the house cover embedded in the published Table I and the sailboat from ImageNet (`ILSVRC2012_val_00015278.JPEG`). Both rows show the absolute difference between cover and stego images in each RGB channel at 1× and 5×.

### Figure 6

| (a) Cover | (b) S-UNIWARD simulation | (c) Asymmetric DeepKeyStego |
| :---: | :---: | :---: |
| ![BOSSbase cover image 9925](results/erratum/fig6-a-cover.png) | ![Simulated S-UNIWARD output](results/erratum/fig6-b-suniward.png) | ![Output of the retrained asymmetric encoder](results/erratum/fig6-c-asymmetric.png) |

All three panels use image `9925.pgm` from BOSSbase 1.01. We used `conseal` to simulate S-UNIWARD embedding for panel (b).

</details>

# Citation
If you find DeepKeyStego useful in your research, please consider to cite the papers:
```
@inproceedings{li2019deepkeystego,
  title={DeepKeyStego: Protecting Communication by Key-Dependent Steganography with Deep Networks},
  author={Li, Zheng and Han, Ge and Guo, Shanqing and Hu, Chengyu},
  booktitle={2019 IEEE 21st International Conference on High Performance Computing and Communications; IEEE 17th International Conference on Smart City; IEEE 5th International Conference on Data Science and Systems (HPCC/SmartCity/DSS)},
  pages={1937--1944},
  year={2019},
  organization={IEEE}
}
```
