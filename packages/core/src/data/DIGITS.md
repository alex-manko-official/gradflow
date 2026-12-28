# Digits sample

[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits) by E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository. [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). The source data and this adaptation are distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Gradflow includes the first 80 examples of each digit from the UCI training file `optdigits.tra` in original file order, for 800 examples total. The original UCI test partition is excluded. The example creates its own train/test split within this sample, so its score is not a benchmark on the UCI test set.

Each line of [digits.txt](digits.txt) contains the digit label followed by 64 pixels in row-major order. Each character uses base 17, from `0` to `G`, to store the original count from 0 to 16. The loader divides by 16 to produce grayscale values from 0 to 1 with sample shape `[8, 8, 1]`.
