"""Localhost-only manual outer-contour dialog for transparent-object sessions."""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .assisted_parametric import load_assisted_session, update_assisted_view


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>透明物体外轮廓标注</title>
<style>
:root { color-scheme: dark; --panel:#20242b; --line:#454c57; --accent:#54d27f; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
       background:#111318; color:#edf1f7; }
header { display:flex; gap:12px; align-items:center; padding:10px 14px; flex-wrap:wrap;
         background:#191c22; border-bottom:1px solid var(--line); position:sticky; top:0; z-index:3; }
header strong { max-width:280px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
header select { max-width:320px; }
button,select,input,textarea { background:#292e37; color:#edf1f7; border:1px solid #555e6b;
  border-radius:5px; padding:7px 9px; }
button { cursor:pointer; } button:hover { border-color:var(--accent); }
button.primary { background:#226b3d; border-color:#43b96b; }
main { display:grid; grid-template-columns:minmax(0,1fr) 320px; min-height:calc(100vh - 58px); }
#stage { overflow:auto; padding:12px; display:flex; align-items:flex-start; justify-content:center; }
#canvasWrap { position:relative; line-height:0; width:100%; min-width:0; }
canvas { display:block; width:100%; max-width:100%; height:auto; background:#090a0c;
         box-shadow:0 0 0 1px #555; cursor:crosshair; }
aside { background:var(--panel); border-left:1px solid var(--line); padding:13px; overflow:auto; }
h3 { margin:14px 0 8px; font-size:14px; color:#bfc8d5; }
.row { display:flex; gap:7px; margin:7px 0; align-items:center; }
.row > * { min-width:0; }
.grow { flex:1; }
#status { color:#9eabbc; font-size:13px; }
#contourList button { width:100%; text-align:left; margin:3px 0; }
.selected { outline:2px solid #54d27f; }
.help { font-size:12px; line-height:1.55; color:#aeb8c6; }
textarea { width:100%; min-height:54px; resize:vertical; }
label { font-size:13px; }
.danger { color:#ff9f9f; }
dialog { max-width:520px; color:#edf1f7; background:#20242b; border:1px solid #596473;
  border-radius:10px; padding:22px; box-shadow:0 18px 60px #000b; }
dialog::backdrop { background:#080a0dcc; }
dialog h2 { margin-top:0; }
dialog p { color:#c3ccd8; line-height:1.6; }
@media(max-width:900px){ main{grid-template-columns:1fr} aside{border-left:0;border-top:1px solid var(--line)} }
</style>
</head>
<body>
<header>
  <strong id="title">手工轮廓标注</strong>
  <select id="viewSelect"></select>
  <span id="status"></span>
  <span class="grow"></span>
  <button id="saveButton" class="primary">保存本视图标注</button>
  <button id="completeButton">完成全部标注</button>
</header>
<main>
  <section id="stage"><div id="canvasWrap"><canvas id="canvas"></canvas></div></section>
  <aside>
    <div class="row"><label><input type="checkbox" id="approved"> 本视图外轮廓已标注并确认</label></div>
    <h3>当前轮廓</h3>
    <div id="contourList"></div>
    <div class="row">
      <select id="roleSelect" class="grow"></select>
      <button id="newButton">新建</button>
      <button id="finishButton">结束绘制</button>
    </div>
    <div class="row">
      <button id="deleteContourButton" class="danger">删除当前轮廓</button>
    </div>
    <h3>标注备注</h3>
    <textarea id="notes"></textarea>
    <h3>操作</h3>
    <div class="help">
      单击轮廓节点并拖动：移动节点<br>
      双击轮廓边：在最近边上增加节点<br>
      右键节点：删除节点<br>
      “新建”后沿物体外边界逐点单击<br>
      点数不少于三个后结束绘制、勾选确认并保存<br>
      系统不会生成或预填任何自动轮廓
    </div>
  </aside>
</main>
<dialog id="annotationDialog">
  <h2>请手工标记物体外轮廓</h2>
  <p>
    系统不会自动输出轮廓。请依次处理俯视图、正视图和侧视图：
    沿物体最外边界逐点单击，闭合后点击“结束绘制”，勾选本视图已确认并保存。
  </p>
  <div class="row">
    <button id="startAnnotationButton" class="primary">开始标记当前视图</button>
    <button id="closeInstructionButton">先查看照片</button>
  </div>
</dialog>
<script>
const canvas=document.getElementById("canvas"), ctx=canvas.getContext("2d");
const viewSelect=document.getElementById("viewSelect"), statusEl=document.getElementById("status");
const roleSelect=document.getElementById("roleSelect"), approvedEl=document.getElementById("approved");
const notesEl=document.getElementById("notes");
let session=null, view=null, imageObj=new Image(), annotations=[], selected=-1;
let dragging=-1, drawing=false, dirty=false;

function api(path, options={}) {
  return fetch(path, options).then(async response=>{
    const payload=await response.json();
    if(!response.ok) throw new Error(payload.error||response.statusText);
    return payload;
  });
}
function canvasPoint(event) {
  const rect=canvas.getBoundingClientRect();
  return [(event.clientX-rect.left)*canvas.width/rect.width,
          (event.clientY-rect.top)*canvas.height/rect.height];
}
function screenRadius() {
  const rect=canvas.getBoundingClientRect();
  return 11*canvas.width/Math.max(rect.width,1);
}
function distance(a,b){ return Math.hypot(a[0]-b[0],a[1]-b[1]); }
function nearestPoint(points,p){
  let best=-1,bestD=Infinity; points.forEach((q,i)=>{const d=distance(q,p);if(d<bestD){best=i;bestD=d;}});
  return bestD<=screenRadius()?best:-1;
}
function segmentProjection(p,a,b){
  const vx=b[0]-a[0],vy=b[1]-a[1],den=vx*vx+vy*vy||1;
  const t=Math.max(0,Math.min(1,((p[0]-a[0])*vx+(p[1]-a[1])*vy)/den));
  const q=[a[0]+t*vx,a[1]+t*vy]; return {q,d:distance(p,q)};
}
function nearestSegment(points,p){
  let best={index:0,q:p,d:Infinity};
  points.forEach((a,i)=>{const b=points[(i+1)%points.length],v=segmentProjection(p,a,b);
    if(v.d<best.d) best={index:i+1,q:v.q,d:v.d};});
  return best;
}
function markDirty(){dirty=true;statusEl.textContent="有未保存修改";}
function draw(){
  if(!imageObj.complete) return;
  ctx.clearRect(0,0,canvas.width,canvas.height); ctx.drawImage(imageObj,0,0);
  annotations.forEach((ann,index)=>{
    const points=ann.points_px||[]; if(!points.length)return;
    ctx.beginPath();ctx.moveTo(points[0][0],points[0][1]);
    points.slice(1).forEach(p=>ctx.lineTo(p[0],p[1]));
    if(points.length>=3)ctx.closePath();
    ctx.lineWidth=(index===selected?4:2)*canvas.width/Math.max(canvas.getBoundingClientRect().width,1);
    ctx.strokeStyle=index===selected?"#54ff83":"#ffc44d";ctx.stroke();
    if(index===selected){
      const r=5*canvas.width/Math.max(canvas.getBoundingClientRect().width,1);
      points.forEach(p=>{ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fillStyle="#5be583";ctx.fill();});
    }
  });
}
function renderLists(){
  const contourList=document.getElementById("contourList"); contourList.innerHTML="";
  annotations.forEach((ann,index)=>{
    const button=document.createElement("button");button.textContent=`${index+1}. ${ann.role} (${ann.points_px.length}点)`;
    if(index===selected)button.classList.add("selected");
    button.onclick=()=>{selected=index;roleSelect.value=ann.role;renderLists();draw();};
    contourList.appendChild(button);
  });
}
function loadView(id){
  if(dirty&&!confirm("当前视图有未保存修改，仍然切换吗？")){viewSelect.value=view.id;return;}
  view=session.views.find(v=>v.id===id); annotations=JSON.parse(JSON.stringify(view.annotations||[]));
  selected=annotations.length?0:-1; approvedEl.checked=!!view.approved; notesEl.value=view.review_notes||"";
  drawing=false;dirty=false;statusEl.textContent=`${view.role} · ${view.image_size_px[0]}×${view.image_size_px[1]}`;
  imageObj=new Image();imageObj.onload=()=>{canvas.width=imageObj.naturalWidth;canvas.height=imageObj.naturalHeight;draw();};
  imageObj.src=`/media/${encodeURIComponent(view.id)}`;
  renderLists(); if(selected>=0)roleSelect.value=annotations[selected].role;
}
function initialize(payload){
  session=payload;document.getElementById("title").textContent=`${session.object_name} · ${session.template}`;
  viewSelect.innerHTML="";session.views.forEach(v=>{const option=document.createElement("option");
    option.value=v.id;option.textContent=`${v.approved?"✓":"○"} ${v.title} [${v.role}]`;viewSelect.appendChild(option);});
  roleSelect.innerHTML="";session.annotation_roles.forEach(role=>{const o=document.createElement("option");o.value=role;o.textContent=role;roleSelect.appendChild(o);});
  loadView(session.views[0].id);
  const needsAnnotation=session.views.some(v=>!(v.annotations||[]).length);
  const dialog=document.getElementById("annotationDialog");
  if(needsAnnotation&&!dialog.open){
    if(dialog.showModal)dialog.showModal();else alert("请依次手工标记本次上传照片中的物体外轮廓");
  }
}
viewSelect.onchange=()=>loadView(viewSelect.value);
roleSelect.onchange=()=>{if(selected>=0){annotations[selected].role=roleSelect.value;markDirty();renderLists();}};
approvedEl.onchange=markDirty;notesEl.oninput=markDirty;
function startContour(role){
  const ann={id:`contour_${Date.now()}`,role:role||roleSelect.value,points_px:[]};
  annotations.push(ann);selected=annotations.length-1;drawing=true;markDirty();renderLists();draw();
}
document.getElementById("newButton").onclick=()=>startContour(roleSelect.value);
document.getElementById("startAnnotationButton").onclick=()=>{
  const dialog=document.getElementById("annotationDialog");if(dialog.open)dialog.close();
  roleSelect.value="object_outer";startContour("object_outer");
};
document.getElementById("closeInstructionButton").onclick=()=>{
  const dialog=document.getElementById("annotationDialog");if(dialog.open)dialog.close();
};
document.getElementById("finishButton").onclick=()=>{drawing=false;
  if(selected>=0&&annotations[selected].points_px.length<3){alert("轮廓至少需要三个点");}
};
document.getElementById("deleteContourButton").onclick=()=>{
  if(selected<0)return;annotations.splice(selected,1);selected=Math.min(selected,annotations.length-1);
  markDirty();renderLists();draw();
};
canvas.onpointerdown=event=>{
  if(selected<0)return;const p=canvasPoint(event),points=annotations[selected].points_px;
  if(drawing){points.push(p);markDirty();draw();return;}
  dragging=nearestPoint(points,p);if(dragging>=0)canvas.setPointerCapture(event.pointerId);
};
canvas.onpointermove=event=>{
  if(selected<0||dragging<0)return;annotations[selected].points_px[dragging]=canvasPoint(event);markDirty();draw();
};
canvas.onpointerup=event=>{dragging=-1;try{canvas.releasePointerCapture(event.pointerId)}catch(_e){}};
canvas.ondblclick=event=>{
  if(selected<0||drawing)return;const points=annotations[selected].points_px,p=canvasPoint(event);
  const nearest=nearestSegment(points,p);points.splice(nearest.index,0,nearest.q);markDirty();draw();
};
canvas.oncontextmenu=event=>{
  event.preventDefault();if(selected<0||drawing)return;const points=annotations[selected].points_px;
  const index=nearestPoint(points,canvasPoint(event));if(index>=0&&points.length>3){points.splice(index,1);markDirty();draw();}
};
document.getElementById("saveButton").onclick=async()=>{
  try{
    const savedViewId=view.id;
    const payload=await api(`/api/views/${encodeURIComponent(view.id)}`,{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({annotations,approved:approvedEl.checked,review_notes:notesEl.value})
    });
    session=payload.session;dirty=false;initialize(session);viewSelect.value=savedViewId;loadView(savedViewId);
    statusEl.textContent="已保存";
  }catch(error){alert(error.message);}
};
document.getElementById("completeButton").onclick=async()=>{
  if(dirty){alert("请先保存当前视图");return;}
  try{const payload=await api("/api/complete",{method:"POST"});
    alert(payload.message);statusEl.textContent=payload.message;
  }catch(error){alert(error.message);}
};
window.addEventListener("beforeunload",event=>{if(dirty){event.preventDefault();event.returnValue="";}});
api("/api/session").then(initialize).catch(error=>{document.body.textContent=error.message;});
</script>
</body></html>
"""


class _ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address,
        handler,
        *,
        session_dir: Path,
        exit_on_complete: bool,
    ):
        super().__init__(address, handler)
        self.session_dir = session_dir
        self.exit_on_complete = exit_on_complete


class _ReviewHandler(BaseHTTPRequestHandler):
    server: _ReviewServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, exc: Exception, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._json({"error": str(exc)}, status=status)

    def _request_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length <= 0 or length > 25 * 1024 * 1024:
            raise ValueError("Invalid request body size")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        return payload

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        if parsed.path == "/":
            data = _HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/session":
            try:
                self._json(load_assisted_session(self.server.session_dir))
            except Exception as exc:
                self._error(exc, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path.startswith("/media/"):
            view_id = unquote(parsed.path[len("/media/") :])
            try:
                session = load_assisted_session(self.server.session_dir)
                view = next(item for item in session["views"] if item["id"] == view_id)
                relative = Path(view["image"])
                path = (
                    self.server.session_dir / relative
                    if not relative.is_absolute() and ".." not in relative.parts
                    else Path()
                )
                if not path.is_file():
                    path = Path(str(view.get("source_image", ""))).expanduser()
                if not path.is_file():
                    raise FileNotFoundError("Source image is unavailable")
                data = path.read_bytes()
                suffix = path.suffix.lower()
                content_type = {
                    ".png": "image/png",
                    ".heic": "image/heic",
                    ".heif": "image/heif",
                }.get(suffix, "image/jpeg")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except StopIteration:
                self._error(KeyError("Unknown assisted view"), HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._error(exc, HTTPStatus.NOT_FOUND)
            return
        self._error(FileNotFoundError("Not found"), HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/views/"):
            view_id = unquote(parsed.path[len("/api/views/") :])
            try:
                payload = self._request_json()
                annotations = payload.get("annotations")
                if not isinstance(annotations, list):
                    raise ValueError("annotations must be a list")
                update_assisted_view(
                    self.server.session_dir,
                    view_id,
                    annotations=annotations,
                    approved=bool(payload.get("approved", False)),
                    review_notes=str(payload.get("review_notes", "")),
                )
                self._json(
                    {
                        "view_id": view_id,
                        "session": load_assisted_session(self.server.session_dir),
                    }
                )
            except KeyError as exc:
                self._error(exc, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._error(exc)
            return
        if parsed.path == "/api/complete":
            try:
                session = load_assisted_session(self.server.session_dir)
                pending = [
                    view["id"] for view in session["views"] if not view.get("approved")
                ]
                if pending:
                    raise ValueError(
                        "仍有未确认视图：" + "、".join(pending)
                    )
                self._json({"message": "所有已上传视图的外轮廓已标注并确认，可以开始尺寸计算。"})
                if self.server.exit_on_complete:
                    threading.Thread(
                        target=self.server.shutdown, daemon=True
                    ).start()
            except Exception as exc:
                self._error(exc)
            return
        self._error(FileNotFoundError("Not found"), HTTPStatus.NOT_FOUND)


def serve_contour_review(
    *,
    session_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    exit_on_complete: bool = True,
) -> str:
    """Serve manual annotation until interrupted or all views are completed."""

    session_dir = session_dir.expanduser().resolve()
    load_assisted_session(session_dir)
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(
            "The contour editor contains local source images and may only bind to localhost"
        )
    server = _ReviewServer(
        (host, int(port)),
        _ReviewHandler,
        session_dir=session_dir,
        exit_on_complete=exit_on_complete,
    )
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    url = "http://%s:%d" % (display_host, actual_port)
    if open_browser:
        webbrowser.open(url)
    print("Manual contour annotation: %s" % url)
    try:
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
    finally:
        server.server_close()
    return url
