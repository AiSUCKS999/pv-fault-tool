"""Read keyed AppTest state across the old and new Streamlit wrappers."""


def app_state(app):
    state = app.session_state
    to_dict = getattr(state, "to_dict", None)
    return to_dict() if to_dict is not None else state.filtered_state


def image_captions(app):
    groups = app.get("image") or app.get("imgs")
    return [image.caption for group in groups for image in group.proto.imgs]
