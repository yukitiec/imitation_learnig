## TODO on MONDAY
todo for ibvs

- **tracking**
→ improve ball tracking performance

- actual ball is not necessarily the highest score, 
- implement MOT using distance and shape matching, fundamental detectio is by template matching
- hungarian algorithm
- track object & remove static one.

- alternative way
- replacing single-frame template matching or Hough circles with 3-frame temporal differencing + brightness/intensity thresholding + connected-components shape filtering, wrapped inside a Kalman filter ROI loop.
- Single-frame methods like Hough circles and template matching fail because a moving ball is rarely a clean circle (due to motion blur) and static backgrounds constantly trigger false positives. Combining motion, color, and trajectory solves both issues in milliseconds on a CPU.
	- 1. Candidate Extraction (Motion + Color)
```text
Instead of searching the whole image for a circle, isolate moving pixels of the right color first:

Three-frame differencing: Compute \(\vert{}I_t - I_{t-1}\vert{} \land \vert{}I_{t+1} - I_t\vert{}\) (or \(\vert{}I_t - I_{t-1}\vert{}\) for zero-latency live streams) to suppress static court lines, spectators, and lighting gradients.
Color-space masking (HSV or Lab): Convert only the moving pixels to HSV or CIE Lab and threshold for the ball's hue/chroma (or high luminance if it's a white ball). Lab separates brightness from color, making it much more resilient to stadium shadows than RGB.

Morphological cleanup: Apply a fast 3x3 morphological opening (to kill single-pixel sensor noise) followed by closing (to merge split halves of a blurred ball).
```

- **IBVS**
→ ibvs: make it work if either cam1 or cam 2 has valid target.
→ designate the reqirement in 4 conditions
→ both, either, cam1 only, cam2 only
→ cam1 can be bottleneck.
→ need to change camera setup for robust detection.
	- but this should be the last experiments to maintain the learned model performance.