import re

import requests
from bs4 import BeautifulSoup


FRSC_URL = "https://nvis.frsc.gov.ng/vehiclemanagement/verifyplateno"


def _compact(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s[:600]


def lookup_plate_frsc(plate: str, timeout=25) -> str:
    """
    Best-effort small-scale lookup against FRSC verify page.
    Returns one combined string if found, else an empty string.
    """
    plate = plate.strip().upper()
    sess = requests.Session()

    r = sess.get(FRSC_URL, timeout=timeout)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")

    form = soup.find("form")
    field_name = None
    hidden = {}

    if form:
        for inp in form.find_all("input"):
            input_type = (inp.get("type") or "").lower()
            name = inp.get("name")
            value = inp.get("value") or ""

            if input_type == "hidden" and name:
                hidden[name] = value

        for inp in form.find_all("input"):
            input_type = (inp.get("type") or "").lower()
            name = inp.get("name")

            if input_type in ("text", "search", "") and name:
                field_name = name
                break

    payload_candidates = []

    if field_name:
        payload = dict(hidden)
        payload[field_name] = plate
        payload_candidates.append(payload)

    for key in ("plateno", "plateNo", "plate_number", "PlateNo", "plate", "numberPlate"):
        payload = dict(hidden)
        payload[key] = plate
        payload_candidates.append(payload)

    for payload in payload_candidates:
        response = sess.post(FRSC_URL, data=payload, timeout=timeout)

        if response.status_code != 200:
            continue

        result_soup = BeautifulSoup(response.text, "lxml")
        text = result_soup.get_text(" ", strip=True)
        upper_text = text.upper()

        if (
            plate not in upper_text
            and "MAKE" not in upper_text
            and "MODEL" not in upper_text
            and "VEHICLE" not in upper_text
        ):
            continue

        table = result_soup.find("table")

        if table:
            cells = [
                cell.get_text(" ", strip=True)
                for cell in table.find_all(["td", "th"])
            ]
            cells = [cell for cell in cells if cell]

            if cells:
                return _compact(" | ".join(cells))

        return _compact(text)

    return ""
