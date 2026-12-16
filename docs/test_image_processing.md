# Image Operation for the Input Images

## Quick Run
### Launch Docker Image
```bash
#training
cd ~/imitation_ws && python3 scripts/launch.py \
  training \
  --name imitation_training_touch \
  --keep

# runtime
cd ~/imitation_ws && python3 scripts/launch.py \
  runtime \
  --name imitation_runtime_touch_build \
  --keep
```

### DIS optical flow

```bash
python3 -m act_pkg.test_img_process \
  --root /workspace/datasets/raw/episode_000001/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --method dis \
  --output /workspace/outputs/dis_comparison.mp4
```

### Test background subtraction
```bash
python3 -m act_pkg.test_img_process \
  --root /workspace/datasets/raw/episode_000001/images \
  --config /workspace/src/act_pkg/config/dataset.yaml \
  --method bgs \
  --output /workspace/outputs/bgs_comparison.mp4
```

## Dashboard
- The generated video contains four panels:

- Position	Content
- Top-left		: Original image1 + processing FPS
- Top-right 	: Original image2
- Bottom-left 	: Processed image1
- Bottom-right 	: Processed image2

## File Structure
```text
- act_pkg/
|-- act_pkg/
|---- optflow.py	# DIS dense optical flow
|---- bgs.py		# Background subtraction with temporal overlays
|---- test_img_process.py 	# Four-panel comparison dashboard
|-- config/
|---- dataset.yaml	# Updated configuration with comments
```


## Overview
- In batting, the robot target is considered to move dynamically.
- To explicitly show which is the target object for deep learning model, dynamic object extraction and motion estimation would be beneficial.
- To achieve both, two methods are considered
1. Optical flow method
    - Rather than sparse optical flow, fast dense optical flow sounds better.
        - not depend on feature extractor.
    - Dense Inverse Search (DIS)-based optical flow
2. Background Subtraction (BGS)
    - This is more lightweight than Optical flow, and can extract what changes,
    - although it is sensitive to the lighting conditions.

- Before incorporating this image operation, I want to check which method is better using the collected data.
- Please make a test implementation using the designated image directories.
- I want to check the 2-by-2 dashboard including four images.
    - top 2 panels show two original images
    - bottom 2 panels show two processed images.
- Please write processing speed by frame rate per second (fps) to the top-left panel.
- directory structure
```text
<root_dir>/
|- image1/
|----- *.png
|- image2/
|----- *.png
```
- To make this implementation easily incorporate into the dataset creation and online inference, please make image operation modular style.
- what to implement : `act_pkg/act_pkg/{optflow.py, bgs.py, test_img_process.py}`, and update `act_pkg/config/dataset.yaml`.

## Dense Inverse Search (DIS)-based optical flow : optflow.py
- Considering the dynamics of batting, optical flow between the current frame and one from 0.1-sec (6 frame) ago would be better.
- The baseline image frame, including whether to use img operation or not, should be determined in yaml file, `act_pkg/config/dataset.yaml`
- This will be input to the model, ACT, Diffusion Policy and Flow matching.
- I want to use same image encoder to the pair of raw image and optical flow image.
- Therefore, two separate image encoder for (img1, optflow1), and (img2,optflow2).
```python
import cv2 as cv

image1_gray = cv.cvtColor(image1, cv.COLOR_BGR2GRAY)
image2_gray = cv.cvtColor(image2, cv.COLOR_BGR2GRAY)

inst = cv.DISOpticalFlow.create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
flow = inst.calc(image1_gray, image2_gray, None)
```
- Reference for DIS
```text
DISのパラメータ調整
DISOpticalFlowクラスには下記のようなパラメータの確認を行うメソッド(get)が用意されています。

メソッド	概要
getFinestScale()	フローが計算されるガウシアンピラミッドの最も細かいレベル
getPatchSize()	マッチングのための画像パッチのサイズ（ピクセル単位）
getPatchStride()	隣接するパッチ間のストライド
getGradientDescentIterations()	Inverse Searchにおける、勾配降下法の最大反復回数
getVariationalRefinementIterations()	スケールごとのVariational Refinementの固定点反復の数
getVariationalRefinementAlpha()	滑らかさ項の重み、
式の
に対応
getVariationalRefinementDelta()	色彩恒常性項の重み、
式の
に対応
getVariationalRefinementGamma()	勾配恒常性項の重み、
式の
に対応
getUseMeanNormalization()	パッチ距離を計算する際に、パッチの平均正規化を使用するかどうか
getUseSpatialPropagation()	良好なオプティカルフローベクトルの空間伝搬を使用するかどうか
```
- 上記を実際に実行するにあたっては、下記のようなコードを実行すれば良いです。
```python
import cv2 as cv

inst = cv.DISOpticalFlow.create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

print(inst.getPatchSize())
```
- DISで用いられるパッチサイズはデフォルトでは、特に指定のない場合は上記を実行した場合8が出力されます。
- パラメータのデフォルト値の確認にあたって、一覧にまとめたそれぞれのメソッドの実行結果を以下で確認しました。
```python
import cv2 as cv

inst = cv.DISOpticalFlow.create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

print(inst.getFinestScale())
print(inst.getPatchSize())
print(inst.getPatchStride())
print(inst.getGradientDescentIterations())
print(inst.getVariationalRefinementIterations())
print(inst.getVariationalRefinementAlpha())
print(inst.getVariationalRefinementDelta())
print(inst.getVariationalRefinementGamma())
print(inst.getUseMeanNormalization())
print(inst.getUseSpatialPropagation())
#実行結果
#1
#8
#3
#25
#5
#20.0
#5.0
#10.0
#True
#True
```
- ここまではパラメータの確認に用いるgetについて確認しましたが、パラメータの指定にあたってはsetが用意されています。setのメソッドはたとえば下記のように実行することができます。
```python
import cv2 as cv

inst = cv.DISOpticalFlow.create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

print(inst.getPatchSize())
inst.setPatchSize(2)
print(inst.getPatchSize())
```

## Background Subtract Method : bgs.py
- In background subtraction, we can tell which region changes from the baseline frame, but does not show the motion.
- Therefore, I want to overlay several BGS-based frame over one image.
- For example, for baseline image is from 0.5 seconds (30 frames) ago, whose frame is designated in `act_pkg/config/dataset.yaml`.
- and, the number of overlaid frames, which is `n_overlay` in `act_pkg/config/dataset.yaml`, designate the comparative frame to compute BGS.
    - For example, if `n_overlay`=4, comparative image is t=0.125 s (7), t=0.25 (15), t=0.375 (22), t=0.5 (30) given t=0 as 0.5 seconds ago.
- Iterate BGS `n_overlay` times and unify the BGS images over one image.
- I want to use same image encoder to the pair of raw image and BGS image.
- Therefore, two separate image encoder for (img1, optflow1), and (img2, optflow2).

- The implementation performs:

1. Grayscale conversion.
2. Absolute difference from the reference frame.
3. Intensity thresholding.
4. Morphological opening, Dilation.
5. Bounding-box size filtering.
6. Temporal overlay generation.