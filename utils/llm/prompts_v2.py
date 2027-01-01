import random

# =====================================================
# TASKS (UNCHANGED)
# =====================================================

TASK_PROMPTS = {

    "ad_detect_presence": [

        "Determine whether the provided time series contains at least one anomalous event. Answer only with YES or NO.",
        "Decide whether an anomaly is present in the provided time series. Return only YES or NO.",
        "Assess whether the signal contains any anomalous behavior. Answer only YES or NO.",
        "Identify whether at least one anomaly occurs in the provided data. Return YES or NO.",
        "Does the provided time series contain an anomalous event? Answer only with YES or NO."
    ],

    "ad_detect_cardinality": [

        "Estimate how many distinct anomalous events are present in the provided time series. Answer with a single integer (min=1, max=5).",
        "Determine the number of anomalous events appearing in the signal. Return a single integer  (min=1, max=5).",
        "Count the anomalous events contained in the provided time series. Answer using one integer  (min=1, max=5).",
        "How many anomalies are present in the signal? Return a single integer (min=1, max=5).",
        "Estimate the number of anomalies of the provided time series. Answer with one integer (min=1, max=5)."
    ],

    "ad_detect_localization": [

        "Identify where the anomalous event occurs within the provided time series. Return a single numeric time instant.",
        "Determine the temporal location of the anomaly. Return a single numeric index.",
        "Locate the anomalous event in the signal. Answer with one numeric time instant.",
        "Identify the timestamp corresponding to the anomaly. Return one number.",
        "Estimate the position of the anomalous event within the series. Return a single numeric value."
    ],

    "ad_explain_dimension": [

        "Identify which dimensions of this time series are anomalous. Return a comma-separated list of dimension indices.",
        "Determine which dimensions exhibit anomalous behavior. Return comma-separated indices.",
        "Specify the dimensions affected by the anomaly. Return a comma-separated list.",
        "Identify the anomalous variables in the multivariate series. Return their indices.",
        "Which dimensions contain anomalies? Return comma-separated dimension indices."
    ],

}


def get_task_prompt(task):
    return random.choice(TASK_PROMPTS[task])


# =====================================================
# OUTPUT FORMAT
# =====================================================

def build_output_format(task):

    base = (
        "You MUST Output ONLY the final answer in the required format."
    )

    if task == "ad_detect_presence":
        return base + " Output format: YES or NO."

    if task == "ad_detect_cardinality":
        return base + " Output format: one integer."

    if task == "ad_detect_localization":
        return base + " Output format: one integer."

    if task == "ad_explain_dimension":
        return base + " Output format: [i,j,k,...]."

    raise ValueError(task)


# =====================================================
# REPRESENTATION DESCRIPTION
# =====================================================

def build_representation_description( representation,dtype, is_extra=False, extra_type=None):

    prefix = ""
    if is_extra:
        prefix =  "An additional representation is also provided. "
    else:
        prefix = "The primary representation of the time series is provided. "
    
    if representation == "raw":
        if not is_extra:
            if dtype == "TSB-U":
                return prefix + \
                       "It consists of the raw numerical values of a univariate time series."
            return prefix + \
                   "It consists of the raw numerical values of a multivariate time series."

        if extra_type == "spectral_image":
            return prefix + \
                   "It consists of raw numerical values of a spectrogram representation."

        if extra_type == "features":
            return prefix + \
                   "It consists of raw numerical values of statistical features computed on temporal subsequences."

        if extra_type == "pamap_image":
            return prefix + \
                   "It consists of raw numerical values of matrix profiles computed at multiple subsequence lengths."

    if representation == "image":
        if not is_extra:
            if dtype == "TSB-U":
                return prefix + \
                       "It consists of a line plot visualization of a univariate time series."

            return prefix + \
                   "It consists of multiple line plots representing the dimensions of a multivariate time series."

        if extra_type == "spectral_image":
            return prefix + \
                   "It consists of a spectrogram image showing frequency content over time."

        if extra_type == "features":
            return prefix + \
                   "It consists of a feature heatmap representing statistical properties of temporal subsequences."

        if extra_type == "pamap_image":
            return prefix + \
                   "It consists of a matrix profile heatmap computed using multiple subsequence lengths."


    if representation == "llm_text":
        if not is_extra:
            return prefix + \
                   "It consists of a textual description generated from the original time series."

        if extra_type == "spectral_image":
            return prefix + \
                   "It consists of a textual description of the spectrogram representation."

        if extra_type == "features":
            return prefix + \
                   "It consists of a textual description of the statistical feature representation."

        if extra_type == "pamap_image":
            return prefix + \
                   "It consists of a textual description of the matrix profile representation."
        
    if representation == "chatts_text":
        if not is_extra:
            return prefix + \
                "It consists of a textual description generated from the original time series by a dedicated time-series model."

        if extra_type == "spectral_image":
            return prefix + \
                "It consists of a textual description of the spectrogram representation, generated by a dedicated time-series model."

        if extra_type == "features":
            return prefix + \
                "It consists of a textual description of the statistical feature representation, generated by a dedicated time-series model."

        if extra_type == "pamap_image":
            return prefix + \
                "It consists of a textual description of the matrix profile representation, generated by a dedicated time-series model."


    raise ValueError(
        f"representation={representation}, extra={extra_type}"
    )



def build_prompt_header(
        task,
        ts_representation,
        extra_modality,
        dtype):

    parts = []

    # context

    parts.append(
        "You are an expert system for time-series anomaly detection."
    )

    # rules

    parts.append(
        "You must analyze the provided representations and produce only the requested answer."
    )

    parts.append(
        build_output_format(task)
    )

    # task

    parts.append(
        "Task: " + get_task_prompt(task)
    )

    # primary representation

    parts.append(
        build_representation_description(
            representation=ts_representation,
            dtype=dtype,
            is_extra=False
        )
    )

    # optional extra representation

    if extra_modality != "ts_only":

        parts.append(
            build_representation_description(
                representation=ts_representation,
                dtype=dtype,
                is_extra=True,
                extra_type=extra_modality
            )
        )

    return "\n\n".join(parts)


def build_ts_extra_description_prompt(dtype, ts_representation):

    base = (
        "You are given an image representation of a time series.\n\n"
        "Your task is to produce a detailed, objective, and exhaustive description "
        "of what is visually observable in the representation.\n"
        "Describe only visible patterns and structures. Do not provide explanations, "
        "causes, diagnoses, or conclusions about the signal.\n\n"
        "For every observed pattern, describe:\n"
        "- what is visible\n"
        "- where it appears in time or position within the representation\n"
        "- how many times it appears, if it is repeated\n"
        "- whether it is localized or extends over a wider region\n\n"
        "Focus on concrete visual evidence that could help another system analyze "
        "the original time series later.\n\n"
    )

    if ts_representation == "features":

        representation = (
            "The image is a feature map computed from temporal subsequences of the "
            "time series.\n"
            "The vertical axis represents different extracted features, while the "
            "horizontal axis represents temporal windows.\n\n"
            "Describe observable variations in feature values over time, including:\n"
            "- regions where feature intensities increase or decrease\n"
            "- abrupt transitions between temporal windows\n"
            "- stable or changing feature patterns\n"
            "- groups of features that behave similarly or differently\n"
            "- localized unusual regions in the feature map\n"
        )

    elif ts_representation == "spectral_image":

        representation = (
            "The image is a spectrogram representation of the time series, showing "
            "frequency content evolving over time.\n"
            "The horizontal axis represents time, the vertical axis represents "
            "frequency components, and the intensity represents signal power.\n\n"
            "Describe observable frequency-time structures, including:\n"
            "- dominant frequency regions and how they change over time\n"
            "- persistent or intermittent frequency patterns\n"
            "- localized increases or decreases in energy\n"
            "- repeated spectral structures\n"
            "- abrupt changes in spectral content at specific time locations\n"
        )

    elif ts_representation == "pamap_image":

        representation = (
            "The image is a multi-scale matrix profile representation of the time "
            "series.\n"
            "The horizontal axis represents temporal position, while the vertical "
            "axis represents different subsequence lengths.\n"
            "The intensity represents the matrix profile values across different "
            "scales.\n\n"
            "Describe observable structures, including:\n"
            "- regions with consistently high or low intensity\n"
            "- temporal locations where patterns change\n"
            "- structures that persist across multiple scales\n"
            "- localized regions that differ from surrounding areas\n"
            "- repeated or isolated visual patterns\n"
        )

    else:
        raise ValueError(ts_representation)


    if dtype == "TSB-U":

        modality = (
            "The representation corresponds to a univariate time series. "
            "Describe the single representation as a whole, referring to temporal "
            "locations visible in the image."
        )

    else:

        modality = (
            "The representation corresponds to a multivariate time series. "
            "The image contains multiple dimensions. Describe each visible dimension "
            "separately when relevant, including differences or similarities between "
            "dimensions and their temporal locations."
        )

    return base + representation + "\n\n" + modality



def build_ts_description_prompt(dtype):
    base_constraints = (
        "You are given a time series image.\n\n"
        "Your task is to produce a detailed, objective, and exhaustive description of what is observable in the signal.\n"
        "Write the description in plain text, in coherent paragraphs.\n"
        "Focus only on observable patterns without providing diagnosis or conclusions.\n"
        "Every described pattern or property must include its approximate temporal location, and eventually how many times it is observable.\n\n"
        "Focus on concrete evidence useful for downstream tasks.\n\n"
    )

    univariate = (
        "- overall signal shape and evolution over time\n"
        "- local and global trends across different time spans\n"
        "- periodicity, seasonality, and repeating temporal structures\n"
        "- level shifts and regime transitions with their time locations\n"
        "- spikes, dips, bursts, and abrupt local variations\n"
        "- changes in volatility, variance, or amplitude over intervals\n"
        "- plateaus, ramps, and oscillatory behaviors\n"
        "- localized irregularities or rare events\n"
        "- alternating stable and unstable temporal regions\n"
    )

    multivariate = (
        "- behavior of each dimension over time\n"
        "- similarities and divergences between dimensions\n"
        "- correlations and how they evolve across intervals\n"
        "- lagged dependencies and synchronization patterns\n"
        "- spikes and abrupt changes per dimension with timing\n"
        "- variance and volatility changes within each series\n"
        "- joint movement patterns and co-variation structures\n"
        "- regime changes affecting subsets of variables\n"
        "- localized cross-dimensional irregular or rare behaviors\n"
    )
    if dtype == "TSB-U":

        return base_constraints + "\n" + univariate + "\n"

    return base_constraints + "\n" + multivariate + "\n"



def build_chatts_description_prompt(dtype):
    base = (
        "You are given the raw numerical values of a time series, provided as one or more numeric channels.\n\n"
        "Produce a detailed, objective and exhaustive description of the observable behavior of the signal.\n"
        "Write plain text in coherent paragraphs, following the temporal order of the signal: describe how it starts, how it evolves and how it ends, using relative expressions such as 'at the beginning', 'then', 'later', 'towards the end'.\n"
        "Do NOT mention numeric time indices, timestamps or point positions. Do not provide diagnoses or conclusions.\n"
        "For each pattern describe what it looks like, how many times it occurs, and whether it is localized or extends over a wide portion of the signal. Amplitudes and levels may be quoted.\n\n"
    )
    univariate = (
        "- overall signal shape and evolution\n- local and global trends\n- periodicity, seasonality and repeating structures\n- level shifts and regime transitions\n"
        "- spikes, dips, bursts and abrupt local variations\n- changes in volatility, variance or amplitude\n- plateaus, ramps and oscillatory behaviors\n"
        "- localized irregularities or rare events\n- alternating stable and unstable regions\n"
    )
    multivariate = (
        "Refer to each dimension by its index (Dimension 0, Dimension 1, ...).\n"
        "- behavior of each dimension\n- similarities and divergences between dimensions\n- correlations and how they evolve\n- lagged dependencies and synchronization patterns\n"
        "- spikes and abrupt changes per dimension\n- variance and volatility changes within each dimension\n- joint movement patterns and co-variation structures\n"
        "- regime changes affecting subsets of dimensions\n- localized cross-dimensional irregular or rare behaviors\n"
    )
    return base + (univariate if dtype == "TSB-U" else multivariate)


def build_chatts_extra_description_prompt(dtype, ts_representation):
    base = (
        "You are given the numerical values of a derived representation of a time series, provided as separate numeric channels. Each channel is labeled with what it represents; refer to the channels using those labels.\n\n"
        "Produce a detailed, objective and exhaustive description of what is observable in these channels.\n"
        "Write plain text in coherent paragraphs, following the temporal order: describe how the channels start, how they evolve and how they end, using relative expressions such as 'at the beginning', 'then', 'later', 'towards the end'.\n"
        "Do NOT mention numeric time indices, timestamps or point positions. Do not provide explanations, diagnoses or conclusions.\n"
        "For each pattern describe what it looks like, which channels are involved, how many times it occurs, and whether it is localized or extends over a wide portion of the sequence.\n\n"
    )
    if ts_representation == "features":
        representation = (
            "Each channel is a statistical feature (catch22 features plus mean and standard deviation) computed over consecutive sliding windows of the time series. "
            "Values are min-max normalized between 0 and 1 for each feature, so describe relative levels and variations, not absolute values.\n\n"
            "Describe:\n- windows where feature levels increase or decrease\n- abrupt transitions between consecutive windows\n- stable or changing feature behavior\n"
            "- features that behave similarly or differently from one another\n- localized unusual regions across the channels\n"
        )
    elif ts_representation == "spectral_image":
        representation = (
            "Each channel is the spectral power at one frequency, evolving over consecutive sliding windows of the time series. "
            "Values are normalized between 0 and 1, so describe relative levels and variations, not absolute values.\n\n"
            "Describe:\n- dominant frequencies and how their power changes\n- persistent or intermittent patterns in specific frequencies\n- localized increases or decreases in energy\n"
            "- repeated spectral structures\n- abrupt changes in spectral content\n"
        )
    elif ts_representation == "pamap_image":
        representation = (
            "Each channel is the matrix profile of the time series computed at one subsequence length (low values mean the subsequence has a close match elsewhere, high values mean it is unusual). "
            "Values are normalized between 0 and 1 for each length, so describe relative levels and variations, not absolute values.\n\n"
            "Describe:\n- regions with consistently high or low values\n- points where the behavior changes\n- structures that persist across several subsequence lengths\n"
            "- localized regions that differ from their surroundings\n- repeated or isolated patterns\n"
        )
    else:
        raise ValueError(ts_representation)
    if dtype == "TSB-U":
        modality = "The representation comes from a univariate time series. Describe the channels as a whole."
    else:
        modality = "The representation was computed from a single dimension of a multivariate time series. Describe the channels as a whole."
    return base + representation + "\n" + modality