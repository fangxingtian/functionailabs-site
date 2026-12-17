"""05:30 AM FunctionMet Operational Briefing renderer (Markdown + standalone HTML)."""

from __future__ import annotations

import html
from src.risk_engine import CopilotRunSummary


def render_markdown_briefing(summary: CopilotRunSummary) -> str:
    """Render a concise executive Markdown 05:30 AM operational briefing."""
    ea = summary.ea_status
    ea_level_str = (
        f"{ea.latest_level_m:.2f} m (as of {ea.latest_reading_utc})"
        if ea.latest_level_m is not None
        else "Unavailable"
    )
    ea_warn_str = (
        "; ".join(f"{w['severity']}: {w['area']}" for w in ea.active_warnings)
        if ea.active_warnings
        else "None active within 15 km"
    )

    lines = [
        f"# FunctionMet 05:30 AM Flood & Rain Action Briefing — [{summary.overall_status}]",
        "",
        f"- **Catchment:** {summary.catchment_name}",
        f"- **Data Source:** {summary.feed_source} (fetched `{summary.fetched_utc}`)",
        f"- **Forecast Window:** `{summary.forecast_start_utc}` → `{summary.forecast_end_utc}` ({summary.forecast_hours} h)",
        f"- **Antecedent Catchment State ({summary.warmup_days}-day warm-up):** Soil Storage `{summary.antecedent_soil_fill_pct:.0f}%` · Routing Storage `{summary.antecedent_routing_fill_pct:.0f}%`",
        f"- **Forecast Rainfall:** `{summary.forecast_total_rain_mm:.1f} mm` total (`{summary.forecast_max_24h_rain_mm:.1f} mm` max 24h)",
        f"- **GR4H Peak Discharge:** `{summary.baseline_peak_m3_s:.2f} m³/s` at `{summary.peak_time_utc}` (K4 ±20% / ±3h band: `{summary.k4_min_peak_m3_s:.2f}–{summary.k4_max_peak_m3_s:.2f} m³/s`)",
        f"- **UK Environment Agency Ground Truth:** {ea.station_label} ({ea.river_name}) — Level `{ea_level_str}` · Warnings: {ea_warn_str}",
        f"- **False Alarms Suppressed vs. Raw Rain Apps:** `{summary.false_alarms_suppressed_count}` of `{len(summary.site_assessments)}` sites",
        "",
        "---",
        "",
        "## Site & Corridor Decision Matrix",
        "",
        "| Site | Vertical | Status | Confidence | Peak vs. Thresholds (m³/s) | False Alarm Suppressed? |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for s in summary.site_assessments:
        sup = "Yes (GR4H soil-aware)" if s.false_alarm_suppressed else "No"
        lines.append(
            f"| **{s.site_name}** | {s.vertical} | **{s.status}** | {s.confidence} | "
            f"`{s.baseline_peak_m3_s:.2f}` (K4 `{s.k4_min_peak_m3_s:.2f}–{s.k4_max_peak_m3_s:.2f}`) / A≥{s.amber_threshold_m3_s:.1f}, R≥{s.red_threshold_m3_s:.1f} | {sup} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Ready-to-Send Operational Drafts (Human-in-the-Loop Approval Required)",
            "",
        ]
    )

    for s in summary.site_assessments:
        lines.extend(
            [
                f"### [{s.status} · {s.confidence} Confidence] {s.site_name}",
                f"- **Channel:** {s.notify_channel}",
                f"- **Action Checklist:** {s.recommended_action}",
                f"- **Meteorological Rationale:** {s.rationale}",
                f"- **Approval Gate:** `[ ] Approve & Send` · `[ ] Hold for Midday Update`",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## K4 Perturbation Sensitivity Breakdown",
            "",
            "| Scenario | Forecast Peak Discharge (m³/s) |",
            "| :--- | ---: |",
        ]
    )
    for k, v in summary.scenario_peaks_m3_s.items():
        lines.append(f"| `{k}` | `{v:.2f}` |")

    lines.extend(
        [
            "",
            "---",
            f"*Provenance: {summary.calibration_provenance}. Scoped catchment runoff & threshold decision support — not a 2D inundation depth map or statutory UK flood warning.*",
        ]
    )
    return "\n".join(lines) + "\n"


def render_html_briefing(summary: CopilotRunSummary) -> str:
    """Render a clean, self-contained HTML 05:30 AM briefing for browser/email demos."""
    badge_colors = {
        "RED": ("#b91c1c", "#fef2f2", "#fecaca"),
        "AMBER": ("#b45309", "#fffbeb", "#fde68a"),
        "GREEN": ("#15803d", "#f0fdf4", "#bbf7d0"),
    }
    fg, bg, bd = badge_colors.get(summary.overall_status, ("#334155", "#f8fafc", "#cbd5e1"))

    ea = summary.ea_status
    ea_level_str = (
        f"{ea.latest_level_m:.2f} m ({html.escape(str(ea.latest_reading_utc))})"
        if ea.latest_level_m is not None
        else "Unavailable"
    )
    ea_warn_str = (
        "; ".join(
            f"{html.escape(w['severity'])}: {html.escape(w['area'])}"
            for w in ea.active_warnings
        )
        if ea.active_warnings
        else "None active within 15 km"
    )

    site_cards = []
    for s in summary.site_assessments:
        s_fg, s_bg, s_bd = badge_colors.get(s.status, ("#334155", "#f8fafc", "#cbd5e1"))
        sup_pill = (
            '<span style="display:inline-block;padding:2px 8px;border-radius:999px;background:#ecfdf5;color:#047857;border:1px solid #a7f3d0;font-size:12px;font-weight:600;">False Alarm Suppressed</span>'
            if s.false_alarm_suppressed
            else ""
        )
        site_cards.append(
            f"""
            <div style="border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-bottom:12px;background:#ffffff;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
                <div>
                  <div style="font-weight:700;font-size:15px;color:#0f172a;">{html.escape(s.site_name)}</div>
                  <div style="font-size:12px;color:#64748b;">{html.escape(s.vertical)} · {html.escape(s.notify_channel)}</div>
                </div>
                <div style="display:flex;gap:6px;align-items:center;">
                  {sup_pill}
                  <span style="padding:3px 10px;border-radius:999px;background:{s_bg};color:{s_fg};border:1px solid {s_bd};font-size:12px;font-weight:700;">
                    {html.escape(s.status)} · {html.escape(s.confidence)}
                  </span>
                </div>
              </div>
              <div style="font-size:13px;color:#0f172a;margin-bottom:6px;"><strong>Action:</strong> {html.escape(s.recommended_action)}</div>
              <div style="font-size:12px;color:#475569;margin-bottom:8px;">{html.escape(s.rationale)}</div>
              <div style="font-size:12px;color:#64748b;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;border-top:1px solid #f1f5f9;padding-top:8px;">
                Peak: {s.baseline_peak_m3_s:.2f} m³/s (K4 band {s.k4_min_peak_m3_s:.2f}–{s.k4_max_peak_m3_s:.2f}) at {html.escape(s.peak_time_utc)} · Thresholds A≥{s.amber_threshold_m3_s:.1f} / R≥{s.red_threshold_m3_s:.1f} · Approval: Pending
              </div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FunctionMet 05:30 AM Ops Briefing — {html.escape(summary.overall_status)}</title>
</head>
<body style="margin:0;padding:24px;background:#f8fafc;color:#0f172a;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;line-height:1.5;">
  <div style="max-width:780px;margin:0 auto;">
    <div style="background:#0f172a;color:#f8fafc;border-radius:12px;padding:22px 24px;margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div>
          <div style="font-size:12px;letter-spacing:0.06em;text-transform:uppercase;color:#94a3b8;font-weight:600;">FunctionMet by FunctionAI · Dawn Decision Workflow</div>
          <h1 style="margin:4px 0 2px;font-size:20px;">05:30 AM Flood &amp; Rain Action Briefing</h1>
          <div style="font-size:12px;color:#cbd5e1;">{html.escape(summary.catchment_name)} · {html.escape(summary.feed_source)}</div>
        </div>
        <div style="padding:6px 14px;border-radius:999px;background:{bg};color:{fg};border:1px solid {bd};font-weight:700;font-size:13px;">
          OVERALL: {html.escape(summary.overall_status)}
        </div>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:18px;">
      <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;">
        <div style="font-size:11px;color:#64748b;text-transform:uppercase;font-weight:600;">GR4H Peak Runoff</div>
        <div style="font-size:18px;font-weight:700;margin-top:2px;">{summary.baseline_peak_m3_s:.2f} m³/s</div>
        <div style="font-size:11px;color:#64748b;">K4 band: {summary.k4_min_peak_m3_s:.2f}–{summary.k4_max_peak_m3_s:.2f}</div>
      </div>
      <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;">
        <div style="font-size:11px;color:#64748b;text-transform:uppercase;font-weight:600;">Soil Storage (S/X1)</div>
        <div style="font-size:18px;font-weight:700;margin-top:2px;">{summary.antecedent_soil_fill_pct:.0f}%</div>
        <div style="font-size:11px;color:#64748b;">{summary.warmup_days}-day rolling warm-up</div>
      </div>
      <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;">
        <div style="font-size:11px;color:#64748b;text-transform:uppercase;font-weight:600;">Forecast Rain (Max 24h)</div>
        <div style="font-size:18px;font-weight:700;margin-top:2px;">{summary.forecast_max_24h_rain_mm:.1f} mm</div>
        <div style="font-size:11px;color:#64748b;">72h total: {summary.forecast_total_rain_mm:.1f} mm</div>
      </div>
      <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;">
        <div style="font-size:11px;color:#64748b;text-transform:uppercase;font-weight:600;">False Alarms Cut</div>
        <div style="font-size:18px;font-weight:700;margin-top:2px;color:#15803d;">{summary.false_alarms_suppressed_count} / {len(summary.site_assessments)}</div>
        <div style="font-size:11px;color:#64748b;">vs. raw rainfall apps</div>
      </div>
    </div>

    <div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 16px;margin-bottom:18px;font-size:13px;">
      <strong>UK Environment Agency Live Check:</strong> {html.escape(ea.station_label)} ({html.escape(ea.river_name)}) ·
      Latest Level: <code>{ea_level_str}</code> · Active Warnings: {ea_warn_str}
    </div>

    <h2 style="font-size:14px;text-transform:uppercase;letter-spacing:0.05em;color:#475569;margin:0 0 10px;">Site Action Checklists (Human-in-the-Loop Approval)</h2>
    {"".join(site_cards)}

    <div style="font-size:11px;color:#64748b;margin-top:16px;padding-top:12px;border-top:1px solid #e2e8f0;">
      <strong>Scientific Provenance &amp; Scope:</strong> {html.escape(summary.calibration_provenance)}.
      Outputs provide catchment-scale runoff &amp; operational threshold decision support and do not replace official UK Environment Agency flood warnings or 2D inundation depth mapping.
      Generated UTC: {html.escape(summary.fetched_utc)}.
    </div>
  </div>
</body>
</html>
"""
