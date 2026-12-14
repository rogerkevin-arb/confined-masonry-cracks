import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
import cv2
import io
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from skimage.morphology import skeletonize
import base64
from io import BytesIO
import gc

import tensorflow.keras.backend as K
import matplotlib.cm as cm

import hashlib
import psutil, os


# =========================
# CONTROL DE MEMORIA
# =========================

def check_memory(limit_mb=2200):
    import psutil, os, gc
    import streamlit as st
    import tensorflow as tf

    process = psutil.Process(os.getpid())
    ram_mb = process.memory_info().rss / 1024**2

    if ram_mb > limit_mb:
        st.warning(f"🚨 Restarting app due to excessive memory usage...")

        # 1. limpiar cachés de Streamlit
        st.cache_data.clear()
        st.cache_resource.clear()

        # 2. limpiar session state (MUY importante)
        for key in list(st.session_state.keys()):
            del st.session_state[key]

        # 3. limpiar TensorFlow
        tf.keras.backend.clear_session()

        # 4. garbage collector agresivo
        gc.collect()
        gc.collect()

        # 5. reinicio Streamlit
        st.rerun()


# ======== mostrar memoria ========
def mostrar_memoria():
    proceso = psutil.Process(os.getpid())
    ram_mb = proceso.memory_info().rss / 1024**2

    st.sidebar.write(f"🧠 RAM Used: {ram_mb:.0f} MB")

    if ram_mb > 1600:
        st.sidebar.error("⚠️ Near limit")
    elif ram_mb > 600:
        st.sidebar.warning("Memory alert")

    return ram_mb
    
# ======== Funciones personalizadas ========
def Weighted_Cross_Entropy(beta):
    def convert_to_logits(y_pred):
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
        return tf.math.log(y_pred / (1 - y_pred))

    def loss(y_true, y_pred):
        y_pred = convert_to_logits(y_pred)
        loss = tf.nn.weighted_cross_entropy_with_logits(logits=y_pred, labels=y_true, pos_weight=beta)
        return tf.reduce_mean(loss)

    return loss

# ======== Cargar modelos ========
@st.cache_resource
def cargar_segmentador():
    return load_model('model_SG.h5', custom_objects={'loss': Weighted_Cross_Entropy(10.0)}, safe_mode=False)

@st.cache_resource
def cargar_clasificador_grieta():
    return load_model('model_CG.h5', safe_mode=False)


# ==================================================
# FUNCION GRAD - CAM
# ==================================================

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.layers[-1].input
        ]
    )

    with tf.GradientTape() as tape:
        tape.watch(img_array)

        conv_outputs, features = grad_model(
            img_array, training=False
        )

        # Obtener logits antes de la sigmoide
        last_layer = model.layers[-1]
        logits = tf.matmul(features, last_layer.kernel)

        if last_layer.use_bias:
            logits = logits + last_layer.bias

        loss = logits[:, 0]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap, tf.reduce_max(heatmap)
    )

    return heatmap.numpy()


def overlay_gradcam(img, heatmap, alpha=0.4):

    heatmap = cv2.resize(
        heatmap, (img.shape[1], img.shape[0])
    )

    heatmap = np.uint8(255 * np.clip(heatmap, 0, 1))

    heatmap = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap, cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        img, 1 - alpha, heatmap, alpha, 0
    )

    return overlay


# ==================================================
# FUNCIONES PARA FOTOS TOMADAS A MAYOR DISTANCIA
# ==================================================

def es_formato_valido(w, h, tolerancia=0.01):
    ratio = w / h
    if abs(ratio - 1.0) < tolerancia:
        return True, "1:1"
    if abs(ratio - (3/4)) < tolerancia:
        return True, "3:4"
    if abs(ratio - (4/3)) < tolerancia:
        return True, "4:3"
    return False, None


def redimensionar_imagen_grande(img, lado_objetivo):
    h, w = img.shape[:2]

    valido, formato = es_formato_valido(w, h)

    if not valido:
        return None, None, None

    # Cuadrada
    if formato == "1:1":

        img_resize = cv2.resize(
            img,
            (lado_objetivo, lado_objetivo),
            interpolation=cv2.INTER_AREA
        )

        return img_resize, lado_objetivo, formato

    # 3:4
    elif formato == "3:4":

        nuevo_w = lado_objetivo
        nuevo_h = int(lado_objetivo * 4 / 3)

        img_resize = cv2.resize(
            img,
            (nuevo_w, nuevo_h),
            interpolation=cv2.INTER_AREA
        )

        return img_resize, lado_objetivo, formato

    # 4:3
    elif formato == "4:3":

        nuevo_h = lado_objetivo
        nuevo_w = int(lado_objetivo * 4 / 3)

        img_resize = cv2.resize(
            img,
            (nuevo_w, nuevo_h),
            interpolation=cv2.INTER_AREA
        )

        return img_resize, lado_objetivo, formato

    
def existe_grieta_en_parche(parche_rgb, umbral_clasificador):
    patch = np.expand_dims(parche_rgb, axis=0)
    pred = model_clasificador_grieta.predict(patch, verbose=0)[0][0]
    return pred >= umbral_clasificador

def segmentar_parche(parche_rgb, umbral):
    patch = np.expand_dims(parche_rgb,axis=0)
    pred = model_segmentador.predict(patch,verbose=0)[0]
    if pred.shape[-1] == 1:
        pred = pred[:, :, 0]
    return (pred > umbral).astype(np.uint8)


# ==================================================
# MENÚ PRINCIPAL
# ==================================================

tarea = "Crack Detection and Segmentation"

subcampo = st.sidebar.radio(
    "Photography type",
    [
        "Close-range images",
        "Long-distance images"
    ]
)
    
mostrar_memoria()
check_memory(2200)

model_segmentador = cargar_segmentador()
model_clasificador_grieta = cargar_clasificador_grieta()

if subcampo == "Close-range images":

    st.title("Automatic Crack Detection and Segmentation - Close-range Images (d ≤ 0.5 m)")

    st.markdown("""
    ### Image upload instructions

    1. Upload square images (recommended 1:1).
    2. Results are not guaranteed for all confined masonry surfaces.
    3. Images captured at larger distances are accepted if they come from high-resolution crops.
    4. For Method 2 (laser measurement or wall distance), use the main camera lens 1x.
    5. Crack segmentation and millimeter-level crack width estimation are automated.
    """)

    # Parámetros
    st.markdown("### Parameters")
    umbral = st.slider("Segmentation threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

    ancho_mm = st.number_input("Real size of green square template (mm) - Method 1", min_value=1.0, max_value=1000.0, value=20.0, step=1.0)
    usar_escala_verde = st.checkbox("Enable automatic green template detection",value=True)
    distancia_muro = st.number_input("Laser measurement or wall distance (m) - Method 2", min_value=0.0, value=0.0, step=0.001, format="%.3f")

    with st.expander("⚙️ mm/pixel Equation Settings"):
        R = st.number_input("R: Image resolution used during calibration",value=2048,step=1)
        K1 = st.number_input("K1: Coefficient 1",value=0.47102,format="%.6f")
        K2 = st.number_input("K2: Coefficient 2",value=-0.013403,format="%.6f")
        st.markdown("**Regression equation obtained from the linear regression ( d(m) vs. mm/pixel )**")
        st.latex(r"\text{Base Equation} = \frac{R}{\text{Resize}}\,(K_1 d + K_2)")

    R_original = st.number_input("If image is cropped from a larger image, enter original resolution (pixels)",min_value=0,value=0,step=1)

    # Subida de imagen
    uploaded_file = st.file_uploader("Upload image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None: 
        
        # detectar si es nueva imagen
        new_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
        if "last_image_hash" not in st.session_state:
            st.session_state.last_image_hash = None
        if st.session_state.last_image_hash != new_hash:
            st.session_state.last_image_hash = new_hash
            # BORRAR TODO LO ANTERIOR
            gc.collect()
            plt.close("all")
            # borrar variables de ejecución anterior
            for k in list(st.session_state.keys()):
                if k != "last_image_hash":
                    del st.session_state[k]
            # 3. limpiar TensorFlow (CLAVE)
            tf.keras.backend.clear_session()
            # 4. forzar garbage collector
            gc.collect()
    
        # recién aquí procesas la imagen
        image = Image.open(uploaded_file).convert("RGB")
        w_original, h_original = image.size
        resized_image = image.resize((512, 512))
        img_input = np.expand_dims(resized_image, axis=0)

        # Segmentación
        prediction = model_segmentador.predict(img_input)[0]
        if prediction.shape[-1] == 1:
            prediction = prediction[:, :, 0]
        mask = (prediction > umbral).astype(np.uint8)

        # Grad CAM
        img_array = img_input.copy()
        heatmap = make_gradcam_heatmap(img_array, model_clasificador_grieta,last_conv_layer_name="conv_pw_13_relu")
        gradcam_img = overlay_gradcam(np.array(resized_image), heatmap)

        
        # Esqueletización
        skeleton = skeletonize(mask).astype(np.uint8)
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        crack_width_map = dist_transform * skeleton * 2
        mean_width = crack_width_map[crack_width_map > 0].mean() if np.any(crack_width_map > 0) else 0
        max_idx = np.unravel_index(np.argmax(crack_width_map), crack_width_map.shape)
        max_width = crack_width_map[max_idx]

        # Detección de escala

        escala_detectada = False
        mm_per_pixel = None
        img_escala_rgb = None

        if usar_escala_verde:

            cv_image = cv2.cvtColor(np.array(resized_image), cv2.COLOR_RGB2BGR)
            img_escala_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB).copy()
            hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
            lower_green = np.array([35,40,40])
            upper_green = np.array([90,255,255])
            mask1 = cv2.inRange(hsv, lower_green, upper_green)
            kernel = np.ones((5,5), np.uint8)
            mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, kernel)
            mask1 = cv2.morphologyEx(mask1, cv2.MORPH_CLOSE, kernel)

            contornos, _ = cv2.findContours(mask1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contornos:
                contorno_mayor = max(contornos, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(contorno_mayor)
                img_escala_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                cv2.rectangle(img_escala_rgb, (x,y), (x+w,y+h), (0,255,0), 5)
                cv2.putText(img_escala_rgb, "Detected", (x,y-20),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,0,0), 2)
                escala_detectada = True
                mm_per_pixel = ancho_mm / np.mean([w,h])

            if contornos:
                contorno_mayor = max(contornos, key=cv2.contourArea)
                epsilon = 0.02 * cv2.arcLength(contorno_mayor, True)
                approx = cv2.approxPolyDP(contorno_mayor, epsilon, True)

                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(approx)
                    img_escala_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                    cv2.rectangle(img_escala_rgb, (x,y), (x+w,y+h), (0,255,0), 5)
                    cv2.putText(img_escala_rgb, "Detected", (x,y-20),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,0,0), 2)
                    escala_detectada = True
                    mm_per_pixel = ancho_mm / np.mean([w,h])

        # ==================================================
        # SECCIÓN 1
        # ==================================================

        # Mostrar resultados: Imagen Original  - Gradcam
        col1, col2 = st.columns(2)

        with col1:
            st.image(resized_image, caption="Original image", use_container_width=True)
        with col2:
            st.image(gradcam_img, caption="Grad-CAM", use_container_width=True)

        # Mostrar Mascara
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            st.image(mask * 255, caption=f"Predicted mask (threshold {umbral})", use_container_width=True)

        # Mapa de ancho de grietas
        fig_width, ax_width = plt.subplots(figsize=(5, 4))
        im = ax_width.imshow(crack_width_map, cmap='jet')
        ax_width.scatter(max_idx[1], max_idx[0], color='white', s=80, edgecolors='black', label='Max Width')
        ax_width.set_title("Crack width map")
        ax_width.axis('off')
        plt.colorbar(im, ax=ax_width, fraction=0.046, pad=0.04, label='Width (Pixels)')
        ax_width.legend()

        buf_width = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf_width, format="png")
        plt.close(fig_width)

        # Preparar imagen de escala
        caption_escala = "Scale Detected" if escala_detectada else "No Scale Detected"

        # ==================================================
        # SECCIÓN 2
        # ==================================================
        st.markdown("---")
        st.markdown("### Results Visualization")

        col_mapa, col_escala = st.columns(2)

        with col_mapa:
            st.image(buf_width.getvalue(),caption="Crack Width Map",use_container_width=True)

        if usar_escala_verde:
            with col_escala:
                st.image(img_escala_rgb, caption=caption_escala, use_container_width=True)

        st.markdown(f"**Image Format:** 1:1")
        st.markdown(f"**Processed Resolution:** 512 × 512 pixels")
        st.markdown(f"**Average Width (Pixels):** {mean_width:.2f}")
        st.markdown(f"**Maximum Width (pixels):** {max_width:.2f}")

        # ==================================================
        # SECCIÓN 3
        # ==================================================
        st.markdown("---")
        st.markdown("### Automatic crack width estimation")

        metodo1, metodo2 = st.columns(2)

        # Método plantilla verde

        with metodo1:
            st.markdown("#### Method 1: Using a Green Template on the Wall")

            if not usar_escala_verde:
                st.info("Green Scale Detection Disabled")

            elif escala_detectada and mm_per_pixel:
                mean_mm = mean_width * mm_per_pixel
                max_mm = max_width * mm_per_pixel
                st.markdown(f"**Scale:** {mm_per_pixel:.2f} mm/pixel")
                st.markdown(f"**Average Width:** {mean_mm:.2f} mm")
                st.markdown(f"**Maximum Width:** {max_mm:.2f} mm")

            else:

                st.markdown("*Could not be calculated because the green template was not detected.*")

        # Método distancia al muro

        with metodo2:
            st.markdown("#### Method 2: Using Laser Measurement or Wall Distance (m)")

            if distancia_muro == 0:
                st.markdown("*No capture distance to the wall is available.*")

            elif distancia_muro < 0.10 or distancia_muro > 1.40 :
                st.error("Distances outside the valid range (0.10 m – 1.40 m)")

            else:

                escala_mm_pixel = (1 / 512) * ( R * (K1 * distancia_muro + K2) )

                if R_original == 0:
                    escala_mm_pixel = (1 / 512) * ( R * (K1 * distancia_muro + K2) )

                else:

                    lado_recorte = max(w_original, h_original)

                    escala_mm_pixel =  (lado_recorte / R_original) * (1 / 512) * ( R * (K1 * distancia_muro + K2) )

                mean_mm_dist = mean_width * escala_mm_pixel
                max_mm_dist = max_width * escala_mm_pixel

                st.markdown(f"**Scale:** {escala_mm_pixel:.2f} mm/pixel")
                st.markdown(f"**Average Width:** {mean_mm_dist:.2f} mm")
                st.markdown(f"**Maximum Width:** {max_mm_dist:.2f} mm")

        # ==================================================
        # SECCION 4: TABLAS DE REFERENCIA
        # ==================================================

        st.markdown("---")

        with st.expander("📚 Damage Classification According to Cracks Induced by Seismic Movements and Progressive Foundation Displacement"):

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    "Table1.png",
                    caption="Seismic Damage Scale for Confined Masonry Structures",
                    use_container_width=True
                )

            with col2:
                st.image(
                    "Table2.png",
                    caption="BRE Digest 251 – Assessment of Damage in Low-Rise Buildings Due to Progressive Foundation Movement",
                    use_container_width=True
                )

        st.markdown("---")
        st.markdown("#### References Used for the Damage Classification Tables:")
        st.markdown("""
        1. BRE Digest 251. Driscoll, R. (1995). Assessment of Damage in Low-Rise Buildings, with Particular Reference to Progressive Foundation Movement. United Kingdom.
        2. Astroza, M., and Figueroa, S. (2000). Scales for Rating Seismic Damage in Walls of Masonry Buildings. XXIX South American Conference on Structural Engineering, Montevideo, Uruguay.
        """)
        
        image.close()
        del image
        del resized_image
        del img_input
        del prediction
        del heatmap
        del gradcam_img
        del skeleton
        del dist_transform
        del crack_width_map
        del mask
        if img_escala_rgb is not None:
            del img_escala_rgb
        gc.collect()

elif subcampo == "Long-distance images":

    st.title("Automatic Crack Detection and Segmentation – Images Captured at Greater Distances from the Wall (d > 0.5 m)")

    st.markdown("""
    ### Instructions
    1. **Does not guarantee good results on all confined masonry surfaces.
    2. For Method 2 (Laser measurement or wall distance (m)), use the main 1× lens (no zoom).
    3. The detection, geometric extraction, and millimeter-level crack width prediction are fully automated.

    - Allowed formats:
        - Square (1:1)
        - Horizontal (4:3)
        - Vertical (3:4)
    - The image will be divided into 512 × 512 patches.
    - Only patches containing cracks will be segmented.

    """)

    st.markdown("""
    ### Capture Range (Camera ↔ Wall):

    - **0.5 m < Capture Distance ≤ 1.4 m (Option A)**
      - Requires images with a minimum resolution of **1536 px** on the shorter side.
      - Also requires **HIGH-QUALITY** images.

    - **1.4 m < Capture Distance ≤ 4.0 m (Option B)**
      - Requires images with a minimum resolution of 4608 px on the shorter side.
      - Also requires **VERY HIGH-QUALITY** images.
    """)

    col1, col2 = st.columns(2)

    with col1:
        resolucion_objetivo = st.radio(
            "Distance Range: Camera ↔ Wall",
            [
                "OptionA",
                "OptionB"
            ],
            index=0,
            horizontal=True
        )

    st.markdown("### Parameters")
    umbral_clasificador = st.slider("Classification Threshold",min_value=0.0,max_value=1.0,value=0.50, step=0.01)
    umbral = st.slider("Segmentation Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="distancia_umbral")

    ancho_mm = st.number_input("Actual Width of the Square Scale (mm) – Method 1", min_value=1.0, max_value=1000.0, value=20.0, step=1.0, key="distancia_plantilla")
    usar_escala_verde = st.checkbox("Enable Automatic Green Scale Detection",value=True)
    distancia_muro = st.number_input("Laser Measurement or Wall Capture Distance (m) – Method 2", min_value=0.0, value=0.0, step=0.001, format="%.3f", key="distancia_muro_lejos")

    with st.expander("⚙️ mm/pixel Equation Settings "):

        R = st.number_input("R: Image Resolution (pixels) of the Tested Images",value=2048,step=1)
        K1 = st.number_input("K1: Coefficient 1",value=0.47102,format="%.6f")
        K2 = st.number_input("K2: Coefficient 2",value=-0.013403,format="%.6f")
        st.markdown("**Function Obtained from the Linear Regression (d(m) vs. mm/pixel):**")
        st.latex(r"\text{Base Equation} = \frac{R}{\text{Resize}}\,(K_1 d + K_2)")

    uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="upload_distancia")

    if uploaded_file is not None:
        
        # detectar si es nueva imagen
        new_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
        if "last_image_hash" not in st.session_state:
            st.session_state.last_image_hash = None
        if st.session_state.last_image_hash != new_hash:
            st.session_state.last_image_hash = new_hash
            # BORRAR TODO LO ANTERIOR
            gc.collect()
            plt.close("all")
            # borrar variables de ejecución anterior
            for k in list(st.session_state.keys()):
                if k != "last_image_hash":
                    del st.session_state[k]
            # 3. limpiar TensorFlow (CLAVE)
            tf.keras.backend.clear_session()
            # 4. forzar garbage collector
            gc.collect()

        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        img_original = np.array(image)
        h0, w0 = img_original.shape[:2]
        valido, formato = es_formato_valido(w0, h0)

        if not valido:
            st.error("Image Dimensions Not Accepted")
            st.stop()

        if resolucion_objetivo == "OptionA":
            lado_objetivo = 1536
        else:
            lado_objetivo = 4608

        img_resize, lado_menor, formato = redimensionar_imagen_grande(img_original,lado_objetivo)

        H, W = img_resize.shape[:2]
        mascara_global = np.zeros((H, W), dtype=np.uint8)
        parches_con_grieta = 0
        parches_sin_grieta = 0

        # Imagen para visualización superpuesta
        img_overlay = img_resize.copy()

        for y in range(0, H, 512):
            for x in range(0, W, 512):
                parche = img_resize[y:y+512, x:x+512]
                hay_grieta = existe_grieta_en_parche(parche, umbral_clasificador)
                if hay_grieta:
                    parches_con_grieta += 1
                    mask_patch = segmentar_parche(parche, umbral)
                    mascara_global[y:y+512, x:x+512] = mask_patch
                    
                    # ==============================
                    # Visualización del parche segmentado
                    # ==============================
                    # Crear parche negro
                    parche_visual = np.zeros((512, 512, 3), dtype=np.uint8)
                    # Dibujar la grieta en blanco
                    parche_visual[mask_patch == 1] = (255, 255, 255)
                    # Colocar el parche sobre la imagen reconstruida
                    img_overlay[y:y+512, x:x+512] = parche_visual

                else:
                    parches_sin_grieta += 1

        mask = mascara_global
        total_parches = parches_con_grieta + parches_sin_grieta

        # Esqueletización
        skeleton = skeletonize(mask).astype(np.uint8)
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        crack_width_map = dist_transform * skeleton * 2
        mean_width = crack_width_map[crack_width_map > 0].mean() if np.any(crack_width_map > 0) else 0
        max_idx = np.unravel_index(np.argmax(crack_width_map), crack_width_map.shape)
        max_width = crack_width_map[max_idx]

        # ==================================================
        # DETECCIÓN DE ESCALA VERDE
        # ==================================================

        escala_detectada = False
        mm_per_pixel = None
        img_escala_rgb = None

        if usar_escala_verde:

            cv_image = cv2.cvtColor(np.array(img_resize), cv2.COLOR_RGB2BGR)
            img_escala_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB).copy()
            hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
            lower_green = np.array([35,40,40])
            upper_green = np.array([90,255,255])
            mask1 = cv2.inRange(hsv, lower_green, upper_green)
            kernel = np.ones((5,5), np.uint8)
            mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, kernel)
            mask1 = cv2.morphologyEx(mask1, cv2.MORPH_CLOSE, kernel)

            contornos, _ = cv2.findContours(mask1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contornos:
                contorno_mayor = max(contornos, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(contorno_mayor)
                img_escala_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                cv2.rectangle(img_escala_rgb, (x,y), (x+w,y+h), (0,255,0), 5)
                cv2.putText(img_escala_rgb, "Detected", (x,y-20),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,0,0), 2)
                escala_detectada = True
                mm_per_pixel = ancho_mm / np.mean([w,h])

            if contornos:
                contorno_mayor = max(contornos, key=cv2.contourArea)
                epsilon = 0.02 * cv2.arcLength(contorno_mayor, True)
                approx = cv2.approxPolyDP(contorno_mayor, epsilon, True)

                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(approx)
                    img_escala_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                    cv2.rectangle(img_escala_rgb, (x,y), (x+w,y+h), (0,255,0), 5)
                    cv2.putText(img_escala_rgb, "Detected", (x,y-20),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,0,0), 2)
                    escala_detectada = True
                    mm_per_pixel = ancho_mm / np.mean([w,h])

        # ==================================================
        # SECCION 1 : IMAGEN + SEGMENTACIÓN
        # ==================================================

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.image(img_resize,
                    caption="Original Image",
                    use_container_width=True)

        with col2:
            st.image(img_overlay,
                    caption="Overlay Segmentation",
                    use_container_width=True)

        # Máscara binaria debajo
        col1, col2, col3 = st.columns([1,2,1])

        with col2:
            st.image(mask*255,
                    caption="Reconstructed Segmentation Mask",
                    use_container_width=True)

        # ==================================================
        # SECCION 2 : MAPA DE ANCHOS Y PLANTILLA DETECTADA
        # ==================================================

        # Mapa de ancho de grietas
        fig_width, ax_width = plt.subplots(figsize=(5, 4))
        im = ax_width.imshow(crack_width_map, cmap='jet')
        ax_width.scatter(max_idx[1], max_idx[0], color='white', s=80, edgecolors='black', label='Maximum Width')
        ax_width.set_title("Crack Width Map")
        ax_width.axis('off')
        plt.colorbar(im, ax=ax_width, fraction=0.046, pad=0.04, label='Crack Width (pixels)')
        ax_width.legend()

        buf_width = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf_width, format="png")
        plt.close(fig_width)

        # Escala verde
        caption_escala = "Detected Scale" if escala_detectada else "Scale Not Detected"

        # Mostrar en seccion
        st.markdown("---")
        st.markdown("### Results Visualization")

        col_mapa, col_escala = st.columns(2)

        with col_mapa:
            st.image(buf_width.getvalue(), caption="Crack Width Map", use_container_width=True)

        if usar_escala_verde:
            with col_escala:
                st.image(img_escala_rgb, caption=caption_escala, use_container_width=True)

        st.markdown(f"**Detected Format:** {formato}")
        st.markdown(f"**Processed Resolution:** {W} x {H}")
        st.markdown(f"**Shorter Side Used:** {lado_menor}")

        st.markdown(f"**Average Width (pixels):** {mean_width:.2f}")
        st.markdown(f"**Maximum Width (pixels):** {max_width:.2f}")

        st.markdown("---")
        st.markdown("#### Patch Classification")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total Patches", total_parches)
        with col_b:
            st.metric("Patches with Cracks", parches_con_grieta)
        with col_c:
            st.metric("Patches without Cracks", parches_sin_grieta)

        # ==================================================
        # SECCION 3 : RESULTADOS
        # ==================================================

        st.markdown("---")
        st.markdown("### Automatic Crack Width Estimation")
        metodo1, metodo2 = st.columns(2)

        with metodo1:
            st.markdown("#### Method 1: Using a Green Template Attached to the Wall")
            if not usar_escala_verde:
                st.info("Green scale detection disabled")
            elif escala_detectada and mm_per_pixel:
                mean_mm = mean_width * mm_per_pixel
                max_mm = max_width * mm_per_pixel
                st.markdown(f"**Scale:** {mm_per_pixel:.2f} mm/pixel")
                st.markdown(f"**Average Width:** {mean_mm:.2f} mm")
                st.markdown(f"**Maximum Width:** {max_mm:.2f} mm")
            else:
                st.markdown("*Unable to calculate because the green template was not detected.*")


        with metodo2:
            st.markdown("##### Method 2: Using Laser Measurement or Wall Distance (m)")
            if distancia_muro == 0:
                st.markdown("*Wall capture distance is not available*")
            elif distancia_muro < 0.4 or distancia_muro > 4:
                st.error("Distance out of range (0.4 m – 4 m)")
            else:
                escala_mm_pixel = (1 / lado_menor) * ( R * (K1 * distancia_muro + K2) )
                mean_mm_dist = mean_width * escala_mm_pixel
                max_mm_dist = max_width * escala_mm_pixel
                st.markdown(f"**Scale:** {escala_mm_pixel:.2f} mm/pixel")
                st.markdown(f"**Average Width:** {mean_mm_dist:.2f} mm")
                st.markdown(f"**Maximum Width:** {max_mm_dist:.2f} mm")

        # ==================================================
        # TABLAS DE REFERENCIA
        # ==================================================

        st.markdown("---")

        with st.expander("📚 Damage Classification Based on Cracks Caused by Seismic Movements and Progressive Foundation Movement"):

            col1, col2 = st.columns(2)
            with col1:
                st.image("Table1.png", caption="Seismic Damage Scale for Confined Masonry",use_container_width=True)
            with col2:
                st.image("Table2.png", caption="BRE Digest 251 – Assessment of Damage in Low-Rise Buildings with Particular Reference to Progressive Foundation Movement",use_container_width=True)

        st.markdown("---")
        st.markdown("#### References Used for the Diagnostic Tables")
        st.markdown("""
        1. BRE Digest 251. Driscoll, R. (1995). *Assessment of Damage in Low-Rise Buildings, with Particular Reference to Progressive Foundation Movement*, United Kingdom.
        2. Astroza, M. y Figueroa, S. (2000). *Escalas para calificar los daños sísmicos en los muros de edificios de albañilería*. XXIX Jornadas Sudamericanas de Ingeniería Estructural, Montevideo, Uruguay.
        """)
        
        image.close()
        del image
        del img_original
        del img_resize
        del img_overlay
        del mascara_global
        del mask
        del skeleton
        del dist_transform
        del crack_width_map
        if img_escala_rgb is not None:
            del img_escala_rgb
        gc.collect()



