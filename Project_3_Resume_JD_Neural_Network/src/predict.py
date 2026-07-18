import numpy as np

from explain import compare_skills


LABEL_NAMES = {0: "Weak Match", 1: "Medium Match", 2: "Strong Match"}


def predict_match(model, resume_text, job_description):
    probabilities = model.predict((np.array([resume_text]), np.array([job_description])), verbose=0)[0]
    predicted_class = int(np.argmax(probabilities))
    skill_info = compare_skills(resume_text, job_description)
    return {
        "predicted_class": predicted_class,
        "predicted_label": LABEL_NAMES[predicted_class],
        "confidence": float(probabilities[predicted_class]),
        "probabilities": {LABEL_NAMES[i]: float(probabilities[i]) for i in range(3)},
        **skill_info,
    }
