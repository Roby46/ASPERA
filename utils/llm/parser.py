
import re
import ast
import numpy as np


def _clean_response(x):
    x = str(x)
    x = re.sub(r"```[a-zA-Z]*", "", x)   # strip code fences
    x = x.replace("```", "")
    return x.strip()


def _find_marked_answer(x):
    """Look for an explicit marker such as 'answer:' / 'final answer:' / 'output:'."""
    m = re.search(
        r"(?:final answer|answer|output)\s*[:\-]\s*(.+)",
        x, flags=re.IGNORECASE
    )
    return m.group(1).strip() if m else None


def parse_yes_no(x):
    x = _clean_response(x)

    # check the marked answer first, then the whole response
    marked = _find_marked_answer(x)
    zones = [marked] if marked else []
    zones.append(x)

    for zone in zones:
        matches = re.findall(r"\b(YES|NO)\b", zone.upper())
        if matches:
            # if both appear, take the most frequent one, or the first one on a tie
            yes_count = matches.count("YES")
            no_count = matches.count("NO")
            if yes_count != no_count:
                return 1 if yes_count > no_count else 0
            return 1 if matches[0] == "YES" else 0

    return None


def parse_int(x, min_val=None, max_val=None):
    x = _clean_response(x)

    marked = _find_marked_answer(x)

    # candidate zones, in order of priority
    zones = []

    if marked:
        zones.append(("marker", marked))

    bold_matches = re.findall(r"\*\*(-?\d+)\*\*", x)
    if bold_matches:
        zones.append(("bold", bold_matches[-1]))

    zones.append(("fallback", x))

    for zone_type, zone in zones:

        if zone_type == "bold":
            val = int(zone)
            if min_val is not None:
                val = max(min_val, val)
            if max_val is not None:
                val = min(max_val, val)
            return val

        # prefer the content inside square brackets, if any
        bracket = re.search(r"\[([^\[\]]*)\]", zone)
        search_zone = bracket.group(1) if bracket else zone
        nums = re.findall(r"-?\d+", search_zone)
        if nums:
            val = int(nums[-1] if zone_type == "marker" else nums[0])
            if min_val is not None:
                val = max(min_val, val)
            if max_val is not None:
                val = min(max_val, val)
            return val

    return None


def _numeric_only(val): return [v for v in val if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)]


def parse_list(x, as_float=None):
    x = _clean_response(x)

    marked = _find_marked_answer(x)
    zones = [marked] if marked else []
    zones.append(x)

    for zone in zones:
        # try to read the whole zone as a Python literal
        try:
            val = ast.literal_eval(zone.strip())
            if isinstance(val, (list, tuple)):
                return _numeric_only(val)
            if isinstance(val, (int, float)):
                return [val]
        except Exception:
            pass

        # otherwise look for bracketed lists, starting from the last one
        bracket_groups = re.findall(r"\[[^\[\]]*\]", zone)
        for candidate in reversed(bracket_groups):
            try:
                val = _numeric_only(ast.literal_eval(candidate))
                if isinstance(val, list) and len(val) > 0:
                    return val
            except Exception:
                nums = re.findall(r"-?\d+\.?\d*", candidate)
                if nums:
                    return [float(n) if (as_float or "." in n) else int(n) for n in nums]

    # last resort: any number in the response
    nums = re.findall(r"-?\d+\.?\d*", x)
    if nums:
        return [float(n) if (as_float or "." in n) else int(n) for n in nums]

    # explicitly handle "no anomalous dimension"
    if re.search(r"\bnone\b|\bno anomalous\b", x, flags=re.IGNORECASE):
        return []

    return None
