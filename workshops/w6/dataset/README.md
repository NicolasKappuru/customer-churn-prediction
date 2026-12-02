# PhysioNet/CinC Challenge 2012 — versioned copy

`physionet2012.zip` is an unmodified copy of the open-access dataset
*Predicting Mortality of ICU Patients: the PhysioNet/Computing in Cardiology Challenge 2012*,
version 1.0.0: <https://physionet.org/content/challenge-2012/1.0.0/>.

| Content | Files |
|---|---|
| `set-a/`, `set-b/`, `set-c/` | 4,000 ICU stays each (`<RecordID>.txt`: `Time, Parameter, Value`) |
| `Outcomes-a.txt`, `Outcomes-b.txt`, `Outcomes-c.txt` | `RecordID, SAPS-I, SOFA, Length_of_stay, Survival, In-hospital_death` |

SHA-256 of `physionet2012.zip`:
`4cf3be02dd5a4476044c5f640d61cf419234b27beb7834cfa8092eed9d7143d1`

## Usage

The W6 pipeline extracts the archive automatically into `workshops/data/physionet2012/`
the first time `01_prepare_data.py` runs (see `ensure_dataset` in
`src/medical_preprocessing.py`). No credentialed PhysioNet account is needed.

## License and attribution

The files are distributed by PhysioNet under the **Open Data Commons Attribution License
v1.0** (ODC-By 1.0): <https://opendatacommons.org/licenses/by/1-0/>. Redistribution is
allowed with attribution. Please cite:

- Silva I, Moody G, Scott DJ, Celi LA, Mark RG. *Predicting In-Hospital Mortality of ICU
  Patients: The PhysioNet/Computing in Cardiology Challenge 2012.* Computing in Cardiology
  2012;39:245–248.
- Goldberger A, et al. *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New
  Research Resource for Complex Physiologic Signals.* Circulation 2000;101(23):e215–e220.
