import json

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    import plotly.express as px
except ImportError:
    px = None

from project_utils import HOURS_PER_YEAR, PC_TO_KM, load_and_prepare


st.set_page_config(page_title="Dark Forest Exoplanet Dashboard", layout="wide")


@st.cache_data
def load_data():
    return load_and_prepare()


def weighted_score(data, habitability_w, distance_w, signal_w):
    total = habitability_w + distance_w + signal_w
    if total == 0:
        total = 1
    score = (
        habitability_w * data["habitability_score"]
        + distance_w * data["distance_score"]
        + signal_w * data["detectability_score"]
    ) / total
    return score * 100


def add_earth_centered_xyz(data, use_log_distance=False):
    coords = data.dropna(subset=["ra", "dec", "sy_dist"]).copy()
    ra_rad = np.deg2rad(coords["ra"])
    dec_rad = np.deg2rad(coords["dec"])
    radius = coords["sy_dist"].clip(lower=0)
    if use_log_distance:
        radius = np.log10(radius + 1)

    coords["x"] = radius * np.cos(dec_rad) * np.cos(ra_rad)
    coords["y"] = radius * np.cos(dec_rad) * np.sin(ra_rad)
    coords["z"] = radius * np.sin(dec_rad)
    return coords


def render_canvas_3d(map_data):
    cols = [
        "pl_name",
        "hostname",
        "x",
        "y",
        "z",
        "sy_dist",
        "distance_ly",
        "pl_eqt",
        "pl_rade",
        "dark_forest_risk_score",
        "risk_candidate",
    ]
    payload = map_data[cols].copy()
    for col in ["x", "y", "z", "sy_dist", "distance_ly", "pl_eqt", "pl_rade", "dark_forest_risk_score"]:
        payload[col] = payload[col].fillna(0).astype(float)
    payload["risk_candidate"] = payload["risk_candidate"].astype(bool)
    points = payload.to_dict(orient="records")
    points_json = json.dumps(points, ensure_ascii=False)

    html = f"""
    <div style="background:white;border-radius:10px;padding:22px 24px 12px 24px;font-family:Arial, sans-serif;">
      <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:24px;">
        <div>
          <h2 style="margin:0 0 6px 0;color:#2f3342;font-size:34px;font-weight:800;">3D 은하계 지도: 지구 기준 Dark Forest 후보 분포</h2>
          <div style="color:#697386;font-size:14px;">마우스로 드래그하면 회전, 휠을 굴리면 확대/축소됩니다.</div>
        </div>
        <div style="color:#697386;font-size:16px;line-height:1.9;min-width:260px;">
          <div style="font-weight:700;margin-bottom:4px;">Dark Forest 분류</div>
          <div><span style="display:inline-block;width:13px;height:13px;border-radius:50%;background:#8d96a6;margin-right:10px;"></span>일반 외계행성</div>
          <div><span style="display:inline-block;width:13px;height:13px;border-radius:50%;background:#3ee6c4;margin-right:10px;"></span>Dark Forest 위험 후보</div>
          <div><span style="display:inline-block;width:13px;height:13px;border-radius:50%;background:#ffb000;margin-right:10px;transform:rotate(45deg);"></span>지구</div>
        </div>
      </div>
      <canvas id="galaxy3d" width="1200" height="760" style="width:100%;height:760px;display:block;"></canvas>
      <div id="tooltip3d" style="position:absolute;display:none;background:#111827;color:white;padding:8px 10px;border-radius:6px;font-size:12px;pointer-events:none;z-index:9999;box-shadow:0 8px 20px rgba(0,0,0,0.25);"></div>
    </div>
    <script>
    const points = {points_json};
    const canvas = document.getElementById("galaxy3d");
    const ctx = canvas.getContext("2d");
    const tooltip = document.getElementById("tooltip3d");
    let rotX = -0.62;
    let rotY = 0.76;
    let zoom = 1.0;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let projected = [];

    const maxAbs = Math.max(1, ...points.flatMap(p => [Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)]));

    function rotateProject(x, y, z) {{
      x = x / maxAbs;
      y = y / maxAbs;
      z = z / maxAbs;

      const cy = Math.cos(rotY), sy = Math.sin(rotY);
      const cx = Math.cos(rotX), sx = Math.sin(rotX);

      let x1 = x * cy + z * sy;
      let z1 = -x * sy + z * cy;
      let y1 = y;

      let y2 = y1 * cx - z1 * sx;
      let z2 = y1 * sx + z1 * cx;
      let x2 = x1;

      const depth = 3.2;
      const perspective = depth / (depth - z2);
      const scale = Math.min(canvas.width, canvas.height) * 0.34 * zoom;
      return {{
        x: canvas.width * 0.50 + x2 * scale * perspective,
        y: canvas.height * 0.52 - y2 * scale * perspective,
        z: z2,
        perspective
      }};
    }}

    function drawLine3d(a, b, color="#d8dee9", width=1) {{
      const pa = rotateProject(a[0], a[1], a[2]);
      const pb = rotateProject(b[0], b[1], b[2]);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
      return [pa, pb];
    }}

    function drawAxis(a, b, color, label) {{
      const ends = drawLine3d(a, b, color, 4);
      const start = ends[0];
      const end = ends[1];
      const angle = Math.atan2(end.y - start.y, end.x - start.x);
      ctx.save();
      ctx.translate(end.x, end.y);
      ctx.rotate(angle);
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(-16, -7);
      ctx.lineTo(-16, 7);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
      ctx.restore();

      ctx.fillStyle = color;
      ctx.font = "bold 18px Arial";
      ctx.fillText(label, end.x + 10, end.y - 10);
    }}

    function drawGrid() {{
      const ticks = [-1, -0.5, 0, 0.5, 1];
      const edge = "#26364d";
      const grid = "rgba(38,54,77,0.55)";

      // Cube edges
      drawLine3d([-1,-1,-1], [1,-1,-1], edge, 2);
      drawLine3d([-1,1,-1], [1,1,-1], edge, 2);
      drawLine3d([-1,-1,1], [1,-1,1], edge, 2);
      drawLine3d([-1,1,1], [1,1,1], edge, 2);
      drawLine3d([-1,-1,-1], [-1,1,-1], edge, 2);
      drawLine3d([1,-1,-1], [1,1,-1], edge, 2);
      drawLine3d([-1,-1,1], [-1,1,1], edge, 2);
      drawLine3d([1,-1,1], [1,1,1], edge, 2);
      drawLine3d([-1,-1,-1], [-1,-1,1], edge, 2);
      drawLine3d([1,-1,-1], [1,-1,1], edge, 2);
      drawLine3d([-1,1,-1], [-1,1,1], edge, 2);
      drawLine3d([1,1,-1], [1,1,1], edge, 2);

      // Three visible grid planes
      for (const t of ticks) {{
        drawLine3d([-1, t, -1], [1, t, -1], grid, 1.2);
        drawLine3d([t, -1, -1], [t, 1, -1], grid, 1.2);
        drawLine3d([-1, -1, t], [1, -1, t], grid, 1.2);
        drawLine3d([t, -1, -1], [t, -1, 1], grid, 1.2);
        drawLine3d([-1, t, -1], [-1, t, 1], grid, 1.2);
        drawLine3d([-1, -1, t], [-1, 1, t], grid, 1.2);
      }}

      // Strong axes through Earth
      drawAxis([-1.16, 0, 0], [1.22, 0, 0], "#e63946", "X");
      drawAxis([0, -1.16, 0], [0, 1.22, 0], "#2a9d8f", "Y");
      drawAxis([0, 0, -1.16], [0, 0, 1.22], "#4361ee", "Z");

      ctx.fillStyle = "#697386";
      ctx.font = "bold 15px Arial";
      const xLabel = rotateProject(1.02, -1.12, -1.05);
      const yLabel = rotateProject(-1.12, 1.02, -1.05);
      const zLabel = rotateProject(-1.15, -1.08, 1.02);
      ctx.fillText("우주 좌표 X (pc)", xLabel.x - 24, xLabel.y + 26);
      ctx.fillText("우주 좌표 Y (pc)", yLabel.x - 54, yLabel.y + 26);
      ctx.fillText("우주 좌표 Z (pc)", zLabel.x - 68, zLabel.y);
    }}

    function draw() {{
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      projected = points.map((p, idx) => {{
        const pr = rotateProject(p.x, p.y, p.z);
        return {{...p, idx, sx: pr.x, sy: pr.y, sz: pr.z, perspective: pr.perspective}};
      }}).sort((a, b) => a.sz - b.sz);

      for (const p of projected) {{
        const baseSize = p.risk_candidate ? 8.2 : 3.0;
        const size = Math.max(1.4, baseSize * p.perspective);
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, size, 0, Math.PI * 2);
        ctx.fillStyle = p.risk_candidate ? "rgba(62,230,196,0.94)" : "rgba(141,150,166,0.42)";
        ctx.fill();
        if (p.risk_candidate) {{
          ctx.strokeStyle = "rgba(255,255,255,0.95)";
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }}
      }}

      drawGrid();

      const earth = rotateProject(0, 0, 0);
      ctx.beginPath();
      ctx.arc(earth.x, earth.y, 18, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255,176,0,0.8)";
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.save();
      ctx.translate(earth.x, earth.y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = "#ffb000";
      ctx.fillRect(-8, -8, 16, 16);
      ctx.restore();
      ctx.fillStyle = "#2f3342";
      ctx.font = "bold 16px Arial";
      ctx.fillText("Earth (0,0,0)", earth.x + 16, earth.y - 16);
    }}

    function nearestPoint(mx, my) {{
      let best = null;
      let bestDist = 9999;
      for (const p of projected) {{
        const dx = p.sx - mx;
        const dy = p.sy - my;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < bestDist) {{
          best = p;
          bestDist = d;
        }}
      }}
      return bestDist < 13 ? best : null;
    }}

    canvas.addEventListener("mousedown", e => {{
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    }});
    window.addEventListener("mouseup", () => dragging = false);
    canvas.addEventListener("mousemove", e => {{
      const rect = canvas.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * canvas.width / rect.width;
      const my = (e.clientY - rect.top) * canvas.height / rect.height;
      if (dragging) {{
        rotY += (e.clientX - lastX) * 0.008;
        rotX += (e.clientY - lastY) * 0.008;
        lastX = e.clientX;
        lastY = e.clientY;
        draw();
      }}
      const hit = nearestPoint(mx, my);
      if (hit) {{
        tooltip.style.display = "block";
        tooltip.style.left = (e.pageX + 14) + "px";
        tooltip.style.top = (e.pageY + 14) + "px";
        tooltip.innerHTML = `<b>${{hit.pl_name}}</b><br>Host: ${{hit.hostname}}<br>Distance: ${{hit.sy_dist.toFixed(2)}} pc / ${{hit.distance_ly.toFixed(2)}} ly<br>Temp: ${{hit.pl_eqt.toFixed(1)}} K<br>Radius: ${{hit.pl_rade.toFixed(3)}} Earth<br>Risk score: ${{hit.dark_forest_risk_score.toFixed(2)}}`;
      }} else {{
        tooltip.style.display = "none";
      }}
    }});
    canvas.addEventListener("wheel", e => {{
      e.preventDefault();
      zoom *= e.deltaY < 0 ? 1.08 : 0.92;
      zoom = Math.max(0.45, Math.min(2.6, zoom));
      draw();
    }}, {{passive:false}});

    draw();
    </script>
    """
    components.html(html, height=880, scrolling=False)


df = load_data()

if "speed_kmh" not in st.session_state:
    st.session_state.speed_kmh = 61000

st.title("삼체 시나리오는 현실에서 가능할까?")
st.caption("NASA Exoplanet Archive raw data + Transiting Planets data")

with st.expander("프로젝트 설명"):
    st.write(
        "NASA 외계행성 데이터에서 생명 가능성, 지구와의 거리, Transit 신호 감지 가능성을 조합해 "
        "외계 교신 후보이자 Dark Forest 위험 후보를 점수화합니다."
    )

with st.sidebar:
    st.header("필터")
    temp_range = st.slider("평형 온도(K)", 0, 2000, (250, 320), 10)
    radius_range = st.slider("행성 반지름(지구=1)", 0.0, 20.0, (0.5, 2.0), 0.1)
    max_distance = st.slider(
        "최대 거리(광년)",
        1,
        int(np.nanpercentile(df["distance_ly"], 95)),
        min(1000, int(np.nanpercentile(df["distance_ly"], 95))),
    )
    methods = st.multiselect(
        "발견 방법",
        sorted(df["discoverymethod"].dropna().unique()),
        default=["Transit"] if "Transit" in set(df["discoverymethod"].dropna()) else None,
    )
    star_types = st.multiselect(
        "별 유형",
        sorted(df["star_type"].dropna().unique()),
        default=sorted(df["star_type"].dropna().unique()),
    )
    log_x = st.checkbox("거리 축 로그 스케일", value=True)

    st.subheader("점수 가중치")
    with st.form("weight_form"):
        habitability_w = st.slider("생명 가능성", 0.0, 1.0, 0.4, 0.05)
        distance_w = st.slider("가까운 거리", 0.0, 1.0, 0.3, 0.05)
        signal_w = st.slider("신호 감지 가능성", 0.0, 1.0, 0.3, 0.05)
        st.form_submit_button("점수 다시 계산")

filtered = df.copy()
filtered = filtered[
    filtered["pl_eqt"].between(temp_range[0], temp_range[1], inclusive="both")
    & filtered["pl_rade"].between(radius_range[0], radius_range[1], inclusive="both")
    & (filtered["distance_ly"] <= max_distance)
    & filtered["star_type"].isin(star_types)
]
if methods:
    filtered = filtered[filtered["discoverymethod"].isin(methods)]

filtered = filtered.copy()
filtered["custom_risk_score"] = weighted_score(filtered, habitability_w, distance_w, signal_w)
filtered["arrival_years"] = filtered["sy_dist"] * PC_TO_KM / st.session_state.speed_kmh / HOURS_PER_YEAR
filtered = filtered.sort_values("custom_risk_score", ascending=False)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Discovery", "Risk Finder", "Signal", "Simulation", "3D Map"]
)

with tab1:
    st.subheader("분석 요약")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("전체 분석 대상", f"{len(df):,}")
    c2.metric("필터 후 후보", f"{len(filtered):,}")
    c3.metric("TOP 후보", filtered["pl_name"].iloc[0] if len(filtered) else "-")
    c4.metric("중앙 답장 시간", f"{filtered['reply_years'].median():,.0f}년" if len(filtered) else "-")

    st.dataframe(
        filtered[
            [
                "pl_name",
                "hostname",
                "star_type",
                "pl_rade",
                "pl_eqt",
                "distance_ly",
                "reply_years",
                "pl_trandep",
                "custom_risk_score",
            ]
        ].head(10),
        use_container_width=True,
    )

with tab2:
    st.subheader("외계행성 발견 흐름")
    yearly = df.dropna(subset=["disc_year"]).groupby("disc_year").size().reset_index(name="count")
    method_counts = df["discoverymethod"].value_counts().head(10).reset_index()
    method_counts.columns = ["method", "count"]
    col1, col2 = st.columns(2)
    with col1:
        if px:
            st.plotly_chart(px.line(yearly, x="disc_year", y="count"), use_container_width=True)
        else:
            st.line_chart(yearly.set_index("disc_year"))
    with col2:
        if px:
            st.plotly_chart(px.bar(method_counts, x="method", y="count"), use_container_width=True)
        else:
            st.bar_chart(method_counts.set_index("method"))

with tab3:
    st.subheader("Dark Forest 위험 후보 탐색")
    if px and len(filtered):
        fig = px.scatter(
            filtered,
            x="distance_ly",
            y="pl_eqt",
            size="pl_rade",
            color="custom_risk_score",
            hover_name="pl_name",
            hover_data=["hostname", "reply_years", "pl_trandep"],
            log_x=log_x,
            color_continuous_scale="Viridis",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(filtered.head(20), use_container_width=True)

with tab4:
    st.subheader("Transit 신호 분석")
    signal = df.dropna(subset=["pl_trandep", "pl_trandur"])
    if px and len(signal):
        fig = px.scatter(
            signal,
            x="pl_trandur",
            y="pl_trandep",
            color="detectability_score",
            hover_name="pl_name",
            log_y=True,
            color_continuous_scale="Plasma",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        df.sort_values("detectability_score", ascending=False)[
            ["pl_name", "pl_trandep", "pl_trandur", "pl_orbper", "sy_tmag", "detectability_score"]
        ].head(15),
        use_container_width=True,
    )

with tab5:
    st.subheader("우주선 속도 시뮬레이션")
    st.session_state.speed_kmh = st.number_input(
        "우주선 속도(km/h)",
        min_value=1000,
        max_value=300000000,
        value=int(st.session_state.speed_kmh),
        step=1000,
    )
    st.write("속도를 바꾸면 도착 예상 시간이 다시 계산됩니다.")
    sim_cols = [
        "pl_name",
        "distance_ly",
        "reply_years",
        "arrival_years",
        "custom_risk_score",
    ]
    st.dataframe(filtered[sim_cols].head(20), use_container_width=True)

with tab6:
    st.subheader("3D 은하계 지도: 지구 기준 공간 분포")
    st.write(
        "왼쪽 필터와 별개로 전체 외계행성 데이터를 사용합니다. "
        "지구를 원점(0, 0, 0)에 두고 RA, Dec, 거리(pc)를 3차원 좌표로 변환했습니다."
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        max_pc = st.slider("표시 최대 거리(pc)", 50, 3000, 2000, 50)
    with col_b:
        map_limit = st.slider("표시할 최대 행성 수", 200, 5000, 3000, 100)
    with col_c:
        risk_highlight_count = st.slider("강조할 위험 후보 수", 5, 100, 25, 5)
    with col_d:
        use_log_3d = st.checkbox("3D 거리 로그 스케일", value=False)

    base_map = df.dropna(subset=["ra", "dec", "sy_dist"]).copy()
    base_map = base_map[base_map["sy_dist"] <= max_pc].sort_values("sy_dist").head(map_limit)
    map_data = add_earth_centered_xyz(base_map, use_log_distance=use_log_3d)

    if len(map_data):
        map_data["risk_candidate"] = False
        top_count = min(risk_highlight_count, len(map_data))
        top_risk_idx = map_data.nlargest(top_count, "dark_forest_risk_score").index
        map_data.loc[top_risk_idx, "risk_candidate"] = True
        render_canvas_3d(map_data)
        risk_count = int(map_data["risk_candidate"].sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("표시 행성 수", f"{len(map_data):,}")
        m2.metric("Dark Forest 위험 후보", f"{risk_count:,}")
        m3.metric("표시 최대 거리", f"{max_pc:,} pc")
    else:
        st.error("3D 지도 데이터가 0개입니다. 표시 최대 거리(pc)를 늘려주세요.")
