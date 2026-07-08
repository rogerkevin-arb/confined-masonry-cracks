import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
import cv2
import io
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from skimage.morphology import skeletonize

import gc
import psutil
import os
import hashlib


# ==================================================
# MEMORY CONTROL
# ==================================================

def check_memory(limit_mb=2200):

    process = psutil.Process(os.getpid())
    ram_mb = process.memory_info().rss / 1024**2

    if ram_mb > limit_mb:

        st.warning("🚨 Restarting app due to excessive memory usage...")

        # Clear Streamlit cache
        st.cache_data.clear()
        st.cache_resource.clear()

        # Clear session state
        for key in list(st.session_state.keys()):
            del st.session_state[key]

        # Clear TensorFlow
        tf.keras.backend.clear_session()

        # Garbage collection
        gc.collect()
        gc.collect()

        st.rerun()



def show_memory():

    process = psutil.Process(os.getpid())
    ram_mb = process.memory_info().rss / 1024**2

    st.sidebar.write(f"🧠 RAM usage: {ram_mb:.0f} MB")

    if ram_mb > 1600:
        st.sidebar.error("⚠️ Close to memory limit")

    elif ram_mb > 600:
        st.sidebar.warning("Memory usage increasing")

    return ram_mb



# ==================================================
# CUSTOM LOSS FUNCTION
# ==================================================

def Weighted_Cross_Entropy(beta):

    def convert_to_logits(y_pred):

        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1 - tf.keras.backend.epsilon()
        )

        return tf.math.log(
            y_pred / (1 - y_pred)
        )


    def loss(y_true, y_pred):

        y_pred = convert_to_logits(y_pred)

        loss = tf.nn.weighted_cross_entropy_with_logits(
            logits=y_pred,
            labels=y_true,
            pos_weight=beta
        )

        return tf.reduce_mean(loss)


    return loss



# ==================================================
# LOAD CRACK MODELS
# ==================================================

@st.cache_resource
def load_crack_segmenter():

    return load_model(
        "model_SG.h5",
        custom_objects={
            "loss": Weighted_Cross_Entropy(10.0)
        },
        safe_mode=False
    )


@st.cache_resource
def load_crack_classifier():

    return load_model(
        "model_CG.h5",
        safe_mode=False
    )



# ==================================================
# GRAD-CAM
# ==================================================

def make_gradcam_heatmap(
        img_array,
        model,
        last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )


    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(img_array)

        loss = predictions[:,0]


    grads = tape.gradient(
        loss,
        conv_outputs
    )


    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0,1,2)
    )


    conv_outputs = conv_outputs[0]


    heatmap = conv_outputs @ pooled_grads[...,tf.newaxis]

    heatmap = tf.squeeze(heatmap)


    heatmap = tf.maximum(
        heatmap,
        0
    ) / tf.math.reduce_max(heatmap)


    return heatmap.numpy()



def overlay_gradcam(
        img,
        heatmap,
        alpha=0.4):

    heatmap = cv2.resize(
        heatmap,
        (img.shape[1], img.shape[0])
    )


    heatmap = np.uint8(
        255 * heatmap
    )


    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )


    overlay = cv2.addWeighted(
        img,
        1-alpha,
        heatmap,
        alpha,
        0
    )


    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )


    return overlay



# ==================================================
# IMAGE FORMAT FUNCTIONS
# ==================================================

def valid_image_format(
        w,
        h,
        tolerance=0.01):

    ratio = w/h


    if abs(ratio-1.0) < tolerance:
        return True,"1:1"


    if abs(ratio-(3/4)) < tolerance:
        return True,"3:4"


    if abs(ratio-(4/3)) < tolerance:
        return True,"4:3"


    return False,None




def resize_large_image(
        img,
        target_side):

    h,w = img.shape[:2]


    valid,format_img = valid_image_format(
        w,h
    )


    if not valid:
        return None,None,None



    if format_img=="1:1":

        img_resize=cv2.resize(
            img,
            (target_side,target_side),
            interpolation=cv2.INTER_AREA
        )

        return img_resize,target_side,format_img



    elif format_img=="3:4":

        new_w=target_side

        new_h=int(
            target_side*4/3
        )


        img_resize=cv2.resize(
            img,
            (new_w,new_h),
            interpolation=cv2.INTER_AREA
        )


        return img_resize,target_side,format_img



    elif format_img=="4:3":

        new_h=target_side

        new_w=int(
            target_side*4/3
        )


        img_resize=cv2.resize(
            img,
            (new_w,new_h),
            interpolation=cv2.INTER_AREA
        )


        return img_resize,target_side,format_img

# ==================================================
# MAIN MENU
# ==================================================

task = "Crack Detection and Segmentation"

show_memory()
check_memory(2200)


# Load only required models
crack_segmenter = load_crack_segmenter()
crack_classifier = load_crack_classifier()


# ==================================================
# CLOSE RANGE MODE
# ==================================================

subfield = st.sidebar.radio(
    "Photography type",
    [
        "Close-range images",
        "Long-distance images"
    ]
)



if subfield == "Close-range images":

    st.title(
        "Automatic Crack Detection and Segmentation - Close-range Images (d ≤ 0.5 m)"
    )


    st.markdown("""
    ### Image upload instructions

    1. Upload square images (recommended 1:1).
    2. Results are not guaranteed for all confined masonry surfaces.
    3. Images captured at larger distances are accepted if they come from high-resolution crops.
    4. For Method 2 (laser measurement or wall distance), use the main camera lens 1x.
    5. Crack segmentation and millimeter-level crack width estimation are automated.
    """)


    st.markdown("### Parameters")


    threshold = st.slider(
        "Segmentation threshold",
        0.0,1.0,0.5,0.01
    )


    scale_mm = st.number_input(
        "Real size of green square template (mm) - Method 1",
        1.0,1000.0,20.0,1.0
    )


    use_green_scale = st.checkbox(
        "Enable automatic green template detection",
        True
    )


    wall_distance = st.number_input(
        "Laser measurement or wall distance (m) - Method 2",
        0.0,
        value=0.0,
        step=0.001,
        format="%.3f"
    )


    with st.expander(
        "⚙️ mm/pixel equation configuration"
    ):

        R = st.number_input(
            "R: Image resolution used during calibration",
            value=2048
        )

        K1 = st.number_input(
            "K1 coefficient",
            value=0.47102,
            format="%.6f"
        )

        K2 = st.number_input(
            "K2 coefficient",
            value=-0.013403,
            format="%.6f"
        )


        st.latex(
            r"\text{Base Equation}=\frac{R}{Resize}(K_1d+K_2)"
        )


    original_resolution = st.number_input(
        "If image is cropped from a larger image, enter original resolution (pixels)",
        min_value=0,
        value=0
    )


    uploaded = st.file_uploader(
        "Upload image (.jpg, .jpeg, .png)",
        type=["jpg","jpeg","png"]
    )



    if uploaded:

        img_hash = hashlib.md5(
            uploaded.getvalue()
        ).hexdigest()


        if st.session_state.get(
            "last_hash"
        ) != img_hash:

            st.session_state.last_hash = img_hash

            plt.close("all")

            for k in list(st.session_state.keys()):

                if k!="last_hash":
                    del st.session_state[k]


            tf.keras.backend.clear_session()

            gc.collect()



        image = Image.open(
            uploaded
        ).convert("RGB")


        w0,h0=image.size


        resized=image.resize(
            (512,512)
        )


        img_input=np.expand_dims(
            resized,
            0
        )


        # Crack segmentation

        prediction = crack_segmenter.predict(
            img_input,
            verbose=0
        )[0]


        if prediction.shape[-1]==1:
            prediction=prediction[:,:,0]


        mask=(
            prediction>threshold
        ).astype(np.uint8)



        # Grad-CAM

        heatmap=make_gradcam_heatmap(
            img_input,
            crack_classifier,
            "conv_pw_13_relu"
        )


        gradcam=overlay_gradcam(
            np.array(resized),
            heatmap
        )



        # Width estimation

        skeleton=skeletonize(mask)

        distance=cv2.distanceTransform(
            mask,
            cv2.DIST_L2,
            5
        )


        width_map=distance*skeleton*2


        mean_width=(
            width_map[width_map>0].mean()
            if np.any(width_map>0)
            else 0
        )


        max_position=np.unravel_index(
            np.argmax(width_map),
            width_map.shape
        )


        max_width=width_map[max_position]



        # Display

        c1,c2=st.columns(2)

        with c1:
            st.image(
                resized,
                caption="Original image",
                use_container_width=True
            )


        with c2:
            st.image(
                gradcam,
                caption="Grad-CAM",
                use_container_width=True
            )


        c1,c2,c3=st.columns([1,2,1])

        with c2:

            st.image(
                mask*255,
                caption=f"Predicted mask (threshold {threshold})",
                use_container_width=True
            )



        st.markdown("---")

        st.subheader(
            "Crack width map"
        )


        fig,ax=plt.subplots(
            figsize=(5,4)
        )


        im=ax.imshow(
            width_map,
            cmap="jet"
        )


        ax.scatter(
            max_position[1],
            max_position[0],
            s=80
        )


        ax.axis("off")

        plt.colorbar(im,ax=ax)


        buffer=io.BytesIO()

        plt.savefig(
            buffer,
            format="png",
            bbox_inches="tight"
        )

        plt.close(fig)



        st.image(
            buffer.getvalue(),
            caption="Crack width distribution map"
        )


        st.markdown("---")

        st.subheader(
            "Pixel crack width results"
        )


        st.write(
            f"Average width: {mean_width:.2f} pixels"
        )

        st.write(
            f"Maximum width: {max_width:.2f} pixels"
        )


# ==================================================
# GREEN SCALE DETECTION
# ==================================================

scale_detected=False
mm_per_pixel=None
scale_image=None


if use_green_scale:

    img_bgr=cv2.cvtColor(
        np.array(resized),
        cv2.COLOR_RGB2BGR
    )


    scale_image=cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    ).copy()


    hsv=cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2HSV
    )


    lower=np.array([35,40,40])
    upper=np.array([90,255,255])


    green_mask=cv2.inRange(
        hsv,
        lower,
        upper
    )


    kernel=np.ones(
        (5,5),
        np.uint8
    )


    green_mask=cv2.morphologyEx(
        green_mask,
        cv2.MORPH_OPEN,
        kernel
    )


    green_mask=cv2.morphologyEx(
        green_mask,
        cv2.MORPH_CLOSE,
        kernel
    )


    contours,_=cv2.findContours(
        green_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    if contours:

        contour=max(
            contours,
            key=cv2.contourArea
        )


        x,y,w,h=cv2.boundingRect(
            contour
        )


        scale_image=cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGR2RGB
        )


        cv2.rectangle(
            scale_image,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            5
        )


        cv2.putText(
            scale_image,
            "Detected",
            (x,y-15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,0,0),
            2
        )


        scale_detected=True

        mm_per_pixel=scale_mm/np.mean([w,h])



# ==================================================
# RESULTS VISUALIZATION
# ==================================================

st.markdown("---")

st.subheader(
    "Automatic crack width estimation"
)


method1,method2=st.columns(2)



# -----------------------------
# Method 1
# -----------------------------

with method1:

    st.markdown(
        "#### Method 1: Green template on wall"
    )


    if not use_green_scale:

        st.info(
            "Green template detection disabled"
        )


    elif scale_detected:

        avg_mm=mean_width*mm_per_pixel

        max_mm=max_width*mm_per_pixel


        st.write(
            f"Scale: {mm_per_pixel:.4f} mm/pixel"
        )

        st.write(
            f"Average crack width: {avg_mm:.3f} mm"
        )

        st.write(
            f"Maximum crack width: {max_mm:.3f} mm"
        )


    else:

        st.warning(
            "Green template was not detected"
        )



# -----------------------------
# Method 2
# -----------------------------

with method2:

    st.markdown(
        "#### Method 2: Laser measurement or wall distance"
    )


    if wall_distance==0:

        st.info(
            "Wall distance not provided"
        )


    elif wall_distance<0.10 or wall_distance>1.40:

        st.error(
            "Distance outside calibration range (0.10 - 1.40 m)"
        )


    else:


        mm_pixel=(
            1/512
        )*(R*(K1*wall_distance+K2))


        avg_mm=mean_width*mm_pixel

        max_mm=max_width*mm_pixel



        st.write(
            f"Scale: {mm_pixel:.4f} mm/pixel"
        )


        st.write(
            f"Average crack width: {avg_mm:.3f} mm"
        )


        st.write(
            f"Maximum crack width: {max_mm:.3f} mm"
        )



# ==================================================
# SCALE IMAGE
# ==================================================

if use_green_scale:

    st.markdown("---")

    st.subheader(
        "Green template detection"
    )


    if scale_image is not None:

        st.image(
            scale_image,
            caption=
            "Detected green template"
            if scale_detected
            else
            "Green template not detected",
            use_container_width=True
        )



# ==================================================
# DAMAGE REFERENCE TABLES
# ==================================================

st.markdown("---")


with st.expander(
    "📚 Crack damage classification reference"
):


    c1,c2=st.columns(2)


    with c1:

        st.image(
            "tabla1.png",
            caption=
            "Seismic damage scale in confined masonry",
            use_container_width=True
        )


    with c2:

        st.image(
            "tabla2.png",
            caption=
            "BRE Digest 251 - Foundation movement damage assessment",
            use_container_width=True
        )



st.markdown("---")

st.markdown(
"""
### References

1. BRE Digest 251. Driscoll, R. (1995). 
*Assessment of Damage in Low-Rise Buildings, with Particular Reference to Progressive Foundation Movement.*

2. Astroza, M. and Figueroa, S. (2000). 
*Scales for seismic damage classification in masonry walls.*
XXIX South American Conference on Structural Engineering.
"""
)



# ==================================================
# MEMORY RELEASE
# ==================================================

image.close()


del image
del resized
del img_input
del prediction
del heatmap
del gradcam
del skeleton
del distance
del width_map
del mask


if scale_image is not None:
    del scale_image


gc.collect()