"""Grade texts for zero-shot CLIP: grade names, one ICDR sentence per grade, and an ICDR
description ensemble (5 per grade).

Copied verbatim from the direction branches: GRADE_NAMES and ICDR_ENSEMBLE from
`src/models/prompt_learner/text_lora_prototypes.py`, ICDR_CLINICAL from
`src/models/prompt_learner/ordinal_geometry.py` (GRADE_PROMPTS["icdr_clinical"]). The
branch prompt learners keep their own copies; tests/test_grade_prompts.py checks they match.
"""

GRADE_NAMES = [
    'no diabetic retinopathy',
    'mild non-proliferative diabetic retinopathy',
    'moderate non-proliferative diabetic retinopathy',
    'severe non-proliferative diabetic retinopathy',
    'proliferative diabetic retinopathy',
]

# One ICDR sentence per grade
ICDR_CLINICAL = [
    'A fundus photograph showing no diabetic retinopathy, with normal retinal vasculature and no microaneurysms or hemorrhages.',
    'A fundus photograph showing mild non-proliferative diabetic retinopathy, characterized by the presence of microaneurysms only.',
    'A fundus photograph showing moderate non-proliferative diabetic retinopathy, with multiple microaneurysms, dot and blot hemorrhages, hard exudates, or cotton wool spots, less than severe.',
    'A fundus photograph showing severe non-proliferative diabetic retinopathy, with extensive intraretinal hemorrhages in four quadrants, venous beading, or intraretinal microvascular abnormalities.',
    'A fundus photograph showing proliferative diabetic retinopathy, characterized by neovascularization on the optic disc or elsewhere, vitreous hemorrhage, or preretinal hemorrhage.',
]

# Several clinical descriptions per grade (ICDR severity scale and typical fundus findings)
ICDR_ENSEMBLE = [
    [
        'A fundus photograph showing no diabetic retinopathy, with normal retinal vasculature and no microaneurysms or hemorrhages.',
        'A healthy retina with a clear optic disc, normal blood vessels and no signs of diabetic retinopathy.',
        'A color fundus image without any microaneurysms, hemorrhages, exudates or new vessels.',
        'A normal fundus photograph of a diabetic patient with no retinal lesions.',
        'Fundus photography graded as ICDR level 0, no apparent retinopathy.',
    ],
    [
        'A fundus photograph showing mild non-proliferative diabetic retinopathy, characterized by the presence of microaneurysms only.',
        'A retina with a few small red dots from microaneurysms and no other diabetic lesions.',
        'A color fundus image with scattered microaneurysms only, the earliest sign of diabetic retinopathy.',
        'Mild diabetic retinopathy with isolated microaneurysms and no hemorrhages or exudates.',
        'Fundus photography graded as ICDR level 1, mild non-proliferative retinopathy.',
    ],
    [
        'A fundus photograph showing moderate non-proliferative diabetic retinopathy, with multiple microaneurysms, dot and blot hemorrhages, hard exudates, or cotton wool spots, less than severe.',
        'A retina with several dot and blot hemorrhages, hard exudates and cotton wool spots.',
        'A color fundus image with more than microaneurysms, such as intraretinal hemorrhages and yellow hard exudates, but no severe signs.',
        'Moderate diabetic retinopathy with hemorrhages and exudates in fewer than four quadrants.',
        'Fundus photography graded as ICDR level 2, moderate non-proliferative retinopathy.',
    ],
    [
        'A fundus photograph showing severe non-proliferative diabetic retinopathy, with extensive intraretinal hemorrhages in four quadrants, venous beading, or intraretinal microvascular abnormalities.',
        'A retina with many intraretinal hemorrhages in all four quadrants and definite venous beading.',
        'A color fundus image with intraretinal microvascular abnormalities and widespread hemorrhages but no new vessels.',
        'Severe diabetic retinopathy meeting the 4-2-1 rule, without neovascularization.',
        'Fundus photography graded as ICDR level 3, severe non-proliferative retinopathy.',
    ],
    [
        'A fundus photograph showing proliferative diabetic retinopathy, characterized by neovascularization on the optic disc or elsewhere, vitreous hemorrhage, or preretinal hemorrhage.',
        'A retina with abnormal new blood vessels growing on the optic disc or along the vascular arcades.',
        'A color fundus image with neovascularization, fibrovascular proliferation or vitreous hemorrhage.',
        'Proliferative diabetic retinopathy with preretinal hemorrhage and fragile new vessels.',
        'Fundus photography graded as ICDR level 4, proliferative retinopathy.',
    ],
]

# Zero-shot prompt sets: per grade, the sentences whose normalised embeddings are averaged
ZERO_SHOT_PROMPT_SETS = {
    "clip_template": [[f"a photo of a {name}."] for name in GRADE_NAMES],
    "icdr_clinical": [[s] for s in ICDR_CLINICAL],
    "icdr_ensemble": ICDR_ENSEMBLE,
}
