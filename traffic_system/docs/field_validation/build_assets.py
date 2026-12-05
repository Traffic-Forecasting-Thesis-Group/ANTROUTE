"""Build the five-case field plan evidence and Word copy from retained study files."""
from pathlib import Path
import csv
import json
import math
import itertools
import heapq
import re
import zipfile
import base64
from xml.sax.saxutils import escape
from shapely import wkt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
IDS = ['r002', 'r005', 'r007', 'r008', 'r011']

def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

nodes = {r['node_id']: r for r in csv_rows(ROOT / 'data/processed/features/road_nodes.csv')}
roads = {r['road_id']: r for r in csv_rows(ROOT / 'data/processed/features/road_segments.csv')}
manifest = json.loads((ROOT / 'configs/live_experiment_manifest.json').read_text())
requests = {r['id']: r for r in manifest['requests']}
runs = [r for r in csv_rows(ROOT / 'outputs/live_sop_runs.csv')
        if r['experiment'] == 'static' and r['algorithm'] in ('antroute', 'cheng')]
geometries = {key: list(wkt.loads(road['geometry_wkt']).coords) for key, road in roads.items()}

def point(node):
    return [float(node['longitude']), float(node['latitude'])]

cases = []
boxes = []
for request_id, req in requests.items():
    run = next(r for r in runs if r['request'] == request_id and r['seed'] == '0' and r['algorithm'] == 'antroute')
    baseline = next(r for r in runs if r['request'] == request_id and r['seed'] == '0' and r['algorithm'] == 'cheng')
    segments = json.loads(run['segments'])
    paths = [geometries[s['road']] for s in segments]
    baseline_paths = [geometries[s['road']] for s in json.loads(baseline['segments'])]
    coords = [xy for path in paths + baseline_paths for xy in path]
    box = [min(x[0] for x in coords), max(x[0] for x in coords),
           min(x[1] for x in coords), max(x[1] for x in coords)]
    boxes.append((request_id, box))
    if request_id in IDS:
        distances = [float(r['distance_travel_m']) / 1000 for r in runs if r['request'] == request_id and r['algorithm'] == 'antroute']
        baseline_distances = [float(r['distance_travel_m']) / 1000 for r in runs if r['request'] == request_id and r['algorithm'] == 'cheng']
        names = []
        for s in segments:
            name = roads[s['road']]['road_name']
            if name and (not names or names[-1] != name):
                names.append(name)
        cases.append(dict(id=request_id, original_at=req['live_at'], origin_node=req['origin'],
                          destination_node=req['destination'], origin=point(nodes[req['origin']]),
                          destination=point(nodes[req['destination']]), city_origin=nodes[req['origin']]['city'],
                          city_destination=nodes[req['destination']]['city'],
                          saved_seed0_km=float(run['distance_travel_m']) / 1000,
                          saved_seed_range_km=[min(distances), max(distances)],
                          baseline_seed0_km=float(baseline['distance_travel_m']) / 1000,
                          baseline_seed_range_km=[min(baseline_distances), max(baseline_distances)],
                          paths=paths, baseline_paths=baseline_paths, named_roads_in_order=names, bbox=box))

def extent(items):
    return [min(b[0] for b in items), max(b[1] for b in items), min(b[2] for b in items), max(b[3] for b in items)]

def dimensions(box):
    return [(box[1] - box[0]) * 111.195 * math.cos(math.radians((box[2] + box[3]) / 2)),
            (box[3] - box[2]) * 111.195]

ranked = heapq.nsmallest(1, ((math.hypot(*dimensions(extent([x[1] for x in group]))),
                            tuple(x[0] for x in group)) for group in itertools.combinations(boxes, 5)))
selected_extent = extent([c['bbox'] for c in cases])
evidence = dict(source_manifest='configs/live_experiment_manifest.json', source_runs='outputs/live_sop_runs.csv',
                illustrative_seed=0, selection='Minimum bounding-box diagonal across all 142506 five-request combinations, using full saved seed-0 ANTROUTE and Cheng geometries; ties ordered by request IDs.',
                best=ranked, extent=selected_extent, approximate_width_height_km=dimensions(selected_extent),
                saved_distance_total_km=sum(c['saved_seed0_km'] for c in cases),
                baseline_distance_total_km=sum(c['baseline_seed0_km'] for c in cases),
                both_distance_total_km=sum(c['saved_seed0_km']+c['baseline_seed0_km'] for c in cases), cases=cases)
assert set(ranked[0][1]) == set(IDS)
assert all(c['city_origin'] == c['city_destination'] == 'Manila' for c in cases)
(OUT / 'five_case_evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')

# Retained OSM road geometry provides the basemap; no fabricated outlines or online tiles.
west, east, south, north = selected_extent
pad = .004
basemap = []
seen = set()
for coords in geometries.values():
    if not any(west-pad <= x <= east+pad and south-pad <= y <= north+pad for x, y in coords):
        continue
    rounded = tuple((round(x, 5), round(y, 5)) for x, y in coords)
    key = min(rounded, rounded[::-1])
    if key not in seen:
        basemap.append(list(rounded))
        seen.add(key)
(OUT / 'map_data.json').write_text(json.dumps(dict(cases=cases, basemap=basemap), separators=(',', ':')), encoding='utf-8')

colors = ['#2563eb', '#d97706', '#059669', '#9333ea', '#dc2626']
fig, ax = plt.subplots(figsize=(8, 8.8))
ax.add_collection(LineCollection(basemap, colors='#d5d9df', linewidths=.35, zorder=1))
for case, color in zip(cases, colors):
    ax.add_collection(LineCollection(case['paths'], colors=color, linewidths=1.6, alpha=.8, zorder=2, label=case['id']))
    ax.add_collection(LineCollection(case['baseline_paths'], colors=color, linewidths=1.7, linestyles='dashed', alpha=.9, zorder=3))
    ax.scatter(*case['origin'], marker='o', c=color, s=40, edgecolors='white', linewidths=.8, zorder=4)
    ax.scatter(*case['destination'], marker='s', c=color, s=40, edgecolors='white', linewidths=.8, zorder=4)
    for role, xy in [('O', case['origin']), ('D', case['destination'])]:
        dx, dy = (6, 7)
        if case['id'] == 'r011' and role == 'O': dx, dy = (6, -14)
        if case['id'] == 'r005' and role == 'O': dx, dy = (6, -14)
        ax.annotate(case['id']+' '+role, xy, xytext=(dx,dy), textcoords='offset points', fontsize=8,
                    bbox=dict(facecolor='white', alpha=.8, edgecolor='none', pad=1), zorder=5)
ax.set_xlim(west-pad,east+pad); ax.set_ylim(south-pad,north+pad)
ax.set_aspect(1 / math.cos(math.radians(14.6)))
ax.set_xlabel('Longitude (degrees east)'); ax.set_ylabel('Latitude (degrees north)')
ax.ticklabel_format(useOffset=False, style='plain')
ax.set_title('Five paired test cases in Manila\nANTROUTE solid; Cheng dashed; saved seed-0 paths')
ax.legend(loc='upper right', framealpha=.95)
fig.text(.1,.025,'Solid: ANTROUTE | Dashed: Cheng | Circles: origins | Squares: destinations\nSource: retained OpenStreetMap network and live_sop_runs.csv. Saved paths are not new driving predictions.',fontsize=8)
fig.tight_layout(rect=[0,.06,1,1]); fig.savefig(OUT/'five_case_map.png', dpi=180); plt.close(fig)
image_data = base64.b64encode((OUT/'five_case_map.png').read_bytes()).decode('ascii')
map_html = '<div id="antroute-paired-map"><img style="display:block;width:100%;height:auto" alt="Five paired Manila cases, with saved ANTROUTE paths drawn solid and Cheng paths dashed; circles mark origins and squares mark destinations" src="data:image/png;base64,'+image_data+'"></div>'
assert len(map_html.encode('utf-8')) < 1024 * 1024
(OUT/'five_case_map.html').write_text(map_html, encoding='utf-8')

def build_word():
    draft = json.loads((OUT/'document_content.json').read_text(encoding='utf-8'))
    ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    def text_runs(text):
        parts = re.split(r'(\*\*.*?\*\*)', text)
        result = ''
        for part in parts:
            bold = part.startswith('**') and part.endswith('**')
            if bold: part = part[2:-2]
            part = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'\1 (\2)', part).replace('`','')
            result += '<w:r>'+('<w:rPr><w:b/></w:rPr>' if bold else '')+'<w:t xml:space="preserve">'+escape(part)+'</w:t></w:r>'
        return result
    def paragraph(text, style=None):
        prop = '<w:pPr>'+('<w:pStyle w:val="'+style+'"/>' if style else '')+'</w:pPr>'
        return '<w:p>'+prop+text_runs(text)+'</w:p>'
    xml = paragraph(draft['title'], 'Title') + paragraph('Field validation plan | Prepared 5 December 2026 | Proposed protocol')
    for block in draft['blocks']:
        if block == 'MAP_PLACEHOLDER':
            xml += '''<w:p><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="5486400" cy="6035040"/><wp:docPr id="1" name="Five route map" descr="Five retained test paths within Manila"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="five_case_map.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="rIdMap"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="5486400" cy="6035040"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'''
            continue
        lines = block.splitlines(); idx = 0
        while idx < len(lines):
            line = lines[idx]
            if line.startswith('|'):
                rows = []
                while idx < len(lines) and lines[idx].startswith('|'):
                    cells = [v.strip() for v in lines[idx].strip().strip('|').split('|')]
                    if not all(re.fullmatch(r':?-+:?', v) for v in cells): rows.append(cells)
                    idx += 1
                cols = max(map(len, rows)); xml += '<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/></w:tblPr><w:tblGrid>'+''.join('<w:gridCol w:w="'+str(9360//cols)+'"/>' for _ in range(cols))+'</w:tblGrid>'
                for ri, row in enumerate(rows):
                    xml += '<w:tr>'+('<w:trPr><w:tblHeader/></w:trPr>' if ri==0 else '')
                    for cell in row:
                        xml += '<w:tc><w:tcPr><w:tcW w:w="'+str(9360//cols)+'" w:type="dxa"/>'+('<w:shd w:fill="E8EEF5"/>' if ri==0 else '')+'</w:tcPr>'+paragraph(('**'+cell+'**') if ri==0 else cell,'TableText')+'</w:tc>'
                    xml += '</w:tr>'
                xml += '</w:tbl>'+paragraph('')
                continue
            if line.strip():
                match = re.match(r'^(#{1,3}) (.*)', line)
                if match: xml += paragraph(match[2], 'Heading'+str(len(match[1])))
                else: xml += paragraph(line)
            idx += 1
    xml += '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1000" w:right="1100" w:bottom="1000" w:left="1100"/></w:sectPr>'
    doc = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="'+ns+'" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><w:body>'+xml+'</w:body></w:document>'
    styles = '<w:styles xmlns:w="'+ns+'"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="110"/></w:pPr></w:pPrDefault></w:docDefaults>'
    for name,size in [('Title',36),('Heading1',29),('Heading2',25),('Heading3',23),('TableText',18)]:
        styles += '<w:style w:type="paragraph" w:styleId="'+name+'"><w:name w:val="'+name+'"/><w:pPr>'+('<w:keepNext/>' if name!='TableText' else '')+'<w:spacing w:before="170" w:after="100"/></w:pPr><w:rPr><w:sz w:val="'+str(size)+'"/>'+('<w:b/>' if name!='TableText' else '')+'</w:rPr></w:style>'
    styles += '<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders>'+''.join('<w:'+x+' w:val="single" w:sz="4" w:color="CDD5DF"/>' for x in ['top','left','bottom','right','insideH','insideV'])+'</w:tblBorders></w:tblPr></w:style></w:styles>'
    with zipfile.ZipFile(OUT/'ANTROUTE_and_Cheng_Five_Case_Field_Validation_Plan.docx','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
        z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr('word/document.xml',doc); z.writestr('word/styles.xml',styles)
        z.writestr('word/_rels/document.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rIdMap" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/five_case_map.png"/></Relationships>')
        z.write(OUT/'five_case_map.png','word/media/five_case_map.png')
    print('Word document generated.')

if (OUT/'document_content.json').exists(): build_word()
print(json.dumps({k:v for k,v in evidence.items() if k!='cases'},indent=2))
