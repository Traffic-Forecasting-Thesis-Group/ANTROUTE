# Five case field validation plan

Open `ANTROUTE_and_Cheng_Five_Case_Field_Validation_Plan.docx` for the English protocol and simple before/during/after driving guide. The five cases reuse requests r002, r005, r007, r008, and r011 from the original live test manifest, with paired ANTROUTE and Cheng drives.

`five_case_map.png` and the self-contained `five_case_map.html` show both algorithms' saved seed-0 routes. These are historical planning references, not new driving observations. `five_case_evidence.json` preserves the coordinates, distance ranges, selected paths, and proximity calculation. `document_content.json` contains the editable document source. The additional map data and preview preserve the supporting authoring artifacts.

To regenerate the Word document and static map, use Python with Shapely and Matplotlib installed, then run from the repository root:

```sh
python traffic_system/docs/field_validation/build_assets.py
```

The generator reads the retained road features and original test outputs. It does not collect current traffic, run field experiments, change calibration, or require a Word installation.
