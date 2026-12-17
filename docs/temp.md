## Incorporate optical flow images to touch_pkg too.
- model formulation and dataset handling should be changed properly.
- For now, I focus on steps from data preparation, convertion and training the model.
- The packages to revise are now `diffusion_pkg` and `flow_pkg`.
- Next, I will move on to `diffusion_pkg` which include force/torque to the dataset.
	- I guess `diffusion_pkg` succeeds to `act_pkg` and `touch_pkg`.
- Please make sure that the image encoder is shared between raw image and optical-flow image.
	- this should be optional in yaml file.
- Please fully refactor the implementations only if updates are necessary to accomodate the optical flow images and data augmentation. Data augmentation may be okay because I have refactored the implementation. However, please check it again.
- Additionally, please log R_F in the same way as diffusion_pkg adn touch_pkg.


