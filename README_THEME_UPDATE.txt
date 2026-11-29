Polytech report layout

The report builder applies the university cover and page header to both report
versions. The template artwork and cover fields are in polytech_assets. Edit
polytech_assets/metadata.json to update the names, academic group or instructor.

Rebuild the comparative report from the validated repository results. Close
the Word document before replacing it.

.venv\Scripts\python.exe build_report.py --comparison comparison_results

The result is report\Gradient_Descent_Group1_Report.docx. Running build_report.py
without --comparison produces report\Gradient_Descent_Baseline_Report.docx
and its speaking notes beside it. Use --output to choose a different destination.
