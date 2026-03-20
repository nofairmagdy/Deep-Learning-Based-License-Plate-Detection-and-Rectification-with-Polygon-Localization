INPUT_DIM     = 208
STRIDE        = 8
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
#Larger training canvas for more cells and easier learning
#INPUT_DIM = 320
shrink_alpha = 1
#Denser grid improves localization for small LPs
PLATE_CH = 0  # plate class channel index (0 if your order is [plate, background])

# ===== WPOD minimal tweaks =====