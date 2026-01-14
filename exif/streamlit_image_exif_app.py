
import streamlit as st
from PIL import Image, ExifTags

st.title('Image Metadata Extractor')

uploaded_file = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png', 'heic'])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    st.write('---')
    st.header('Basic Image Info')
    info_dict = {
        'Filename': uploaded_file.name,
        'Image Size': image.size,
        'Image Height': image.height,
        'Image Width': image.width,
        'Image Format': image.format,
        'Image Mode': image.mode,
        'Image is Animated': getattr(image, 'is_animated', False),
        'Frames in Image': getattr(image, 'n_frames', 1)
    }
    for label, value in info_dict.items():
        st.write(f'{label}: {value}')
    st.header('EXIF Metadata')
    exifdata = image.getexif()
    if len(exifdata) == 0:
        st.write('No EXIF metadata found.')
    else:
        for tag_id in exifdata:
            tag = ExifTags.TAGS.get(tag_id, tag_id)
            data = exifdata.get(tag_id)
            if isinstance(data, bytes):
                try:
                    data = data.decode()
                except:
                    pass
            st.write(f'{tag}: {data}')
    st.write('---')
    st.header('Key Camera Details')
    def get_exif_value(key):
        for tag_id in exifdata:
            tag = ExifTags.TAGS.get(tag_id, tag_id)
            if tag == key:
                return exifdata.get(tag_id)
        return 'Not Available'
    aperture = get_exif_value('FNumber')
    focal_length = get_exif_value('FocalLength')
    iso = get_exif_value('ISOSpeedRatings')
    exposure_time = get_exif_value('ExposureTime')
    model = get_exif_value('Model')
    lens_model = get_exif_value('LensModel')
    color_space = get_exif_value('ColorSpace')
    st.write(f"Camera Model: {model}")
    st.write(f"Lens Model: {lens_model}")
    st.write(f"Aperture (FNumber): {aperture}")
    st.write(f"Focal Length: {focal_length}")
    st.write(f"ISO: {iso}")
    st.write(f"Exposure Time: {exposure_time}")
    st.write(f"Color Space: {color_space}")
