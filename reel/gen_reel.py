"""Transforma os slides PNG de um carrossel em um Reel 9:16 animado.

Uso:
  python3 gen_reel.py PASTA_SLIDES SAIDA.mp4 [stickers.json] [--stills] [--bg=PASTA_FUNDOS]

--force: gera mesmo se a revisão automática reprovar (NUNCA usar pra post automático).
--bg=PASTA_FUNDOS (obrigatório pra post automático): export do Canva de uma cópia do post sem textos e
  figurinhas (mesmos nomes s1.png...). Com ele o fundo fica exato: o texto não aparece
  antes da hora nem duplicado, e a figurinha sai inteira.

PASTA_SLIDES: s1.png, s2.png, ... (export do Canva, 1080 de largura)
stickers.json (opcional): {"1": [[left, top, width, height], ...], ...} em pixels do PNG.
  São as figurinhas (imagens) de cada página, lidas do Canva. Elas entram com
  "pulinho" e ficam se mexendo. Sem o arquivo, elas são achadas sozinhas pela imagem.
Precisa de: python3, opencv-python, numpy, ffmpeg.
"""
import cv2, numpy as np, subprocess, sys, os, math, json, glob, re, tempfile, shutil

W, H, FPS = 1080, 1920, 30
TRANS = 0.45


def ease_out(x): x = min(max(x, 0), 1); return 1 - (1 - x) ** 3
def ease_back(x):
    x = min(max(x, 0), 1); c = 1.9; return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def corner_bg(im):
    pts = np.concatenate([im[5:40, 5:40].reshape(-1, 3), im[5:40, -40:-5].reshape(-1, 3)])
    return np.median(pts, 0), pts.std(0).mean()


def auto_stickers(im):
    """Acha as figurinhas pelo tanto de cores (texto e cards têm poucas, a personagem tem muitas)."""
    bg, tex = corner_bg(im)
    d = (np.abs(im.astype(int) - bg).sum(2) > (60 if tex > 6 else 40)).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(d)
    out = []
    for k, (x, y, w, h, a) in enumerate(st[1:], 1):
        if not (100 <= w <= 520 and 100 <= h <= 520): continue
        px = im[l == k] >> 4
        q = px[:, 0].astype(int) * 256 + px[:, 1].astype(int) * 16 + px[:, 2]
        _, c = np.unique(q, return_counts=True)
        if (c >= 40).sum() >= 65: out.append([int(x), int(y), int(w), int(h)])
    return out


def detect(im, stickers, first, clean=None):
    h, w = im.shape[:2]
    bg, tex = corner_bg(im)
    if clean is not None:
        # fundo limpo exportado do Canva (sem textos e figurinhas): diferença exata
        diff = np.abs(im.astype(int) - clean.astype(int)).sum(2) > 30
    else:
        diff = np.abs(im.astype(int) - bg).sum(2) > (60 if tex > 6 else 40)
    smask = np.zeros((h, w), np.uint8)
    for (x, y, sw, sh) in stickers:
        smask[max(0, y - 6):y + sh + 6, max(0, x - 6):x + sw + 6] = 1
    d = (diff & (smask == 0)).astype(np.uint8)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.dilate(d, np.ones((22, 44), np.uint8))  # junta as palavras de uma linha
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    blocks = []
    for x, y, bw, bh, area in st[1:]:
        if area < 700: continue
        if clean is None and bw * bh > 0.6 * w * h: continue  # painel de fundo: fica parado
        x0, y0 = max(0, x - 4), max(0, y - 4)
        blocks.append((x0, y0, min(w, x + bw + 4), min(h, y + bh + 4)))
    blocks.sort(key=lambda b: (b[1] // 30, b[0]))
    # cronograma
    elems = []
    # no 1º slide o texto já está na tela no primeiro quadro (capa e gancho)
    t = -0.55 if first else 0.5
    gap = 0.05 if first else min(0.6, max(0.3, 2.6 / max(1, len(blocks))))
    for b in blocks:
        bw, bh = b[2] - b[0], b[3] - b[1]
        kind = 'wipeh' if bh < 34 and bw > 3 * bh else ('wipe' if bw < 40 and bh > 3 * bw else 'up')
        elems.append((b, t, kind)); t += gap
    t_st = max(t, 0.5 if first else 1.0) + 0.1
    for (x, y, sw, sh) in stickers:
        elems.append(((max(0, x - 4), max(0, y - 4), min(w, x + sw + 4), min(h, y + sh + 4)), t_st, 'sticker'))
        t_st += 0.35
    # duração: tempo de leitura pelo volume de "tinta" no slide
    ink = diff.mean()
    # (a Lalá pediu mais tempo de leitura: cada slide fica pelo menos ~3 s parado depois de completo)
    dur = 4.0 + 0.45 * len(blocks) + 8.0 * ink
    if first: dur = min(dur, 6.0)  # capa: só o gancho, não precisa demorar
    dur = min(10.0, max(5.0 if first else 7.0, dur, t_st + 2.5))
    return elems, dur, bg, tex


def prep(path, stickers, first, clean_path=None):
    im = cv2.imread(path)
    clean = cv2.imread(clean_path) if clean_path and os.path.exists(clean_path) else None
    if clean is not None and clean.shape != im.shape:
        clean = cv2.resize(clean, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA)
    if im.shape[1] != 1080:
        s = 1080 / im.shape[1]
        im = cv2.resize(im, (1080, int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
        if stickers: stickers = [[int(v * s) for v in b] for b in stickers]
    if stickers is None: stickers = auto_stickers(im)
    if clean is not None and im.shape[1] != clean.shape[1]:
        clean = cv2.resize(clean, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA)
    elems, dur, bg, tex = detect(im, stickers, first, clean)
    # fundo sem os elementos: cada bloco é coberto pela cor ao redor dele
    # (assim texto dentro de card some sem apagar o card); figurinha e fundo com textura: inpaint
    base = im.copy(); hh, ww = im.shape[:2]
    imask = np.zeros((hh, ww), np.uint8)
    for (x0, y0, x1, y1), _, kind in elems:
        if tex > 6:
            imask[y0:y1, x0:x1] = 255; continue
        a0, b0, a1, b1 = max(0, x0 - 3), max(0, y0 - 3), min(ww, x1 + 3), min(hh, y1 + 3)
        ring = np.concatenate([im[b0:b0 + 2, a0:a1].reshape(-1, 3), im[b1 - 2:b1, a0:a1].reshape(-1, 3),
                               im[b0:b1, a0:a0 + 2].reshape(-1, 3), im[b0:b1, a1 - 2:a1].reshape(-1, 3)])
        med = np.median(ring, 0)
        if kind == 'sticker' and (np.abs(ring.astype(int) - med).sum(1) > 30).mean() > 0.15:
            imask[y0:y1, x0:x1] = 255; continue  # figurinha em cima de borda de card
        base[y0:y1, x0:x1] = med
    if imask.any():
        base = cv2.inpaint(base, imask, 5, cv2.INPAINT_TELEA)
    if clean is not None:
        base = clean.copy()  # fundo exato: nada de texto ou figurinha "fantasma" no fundo
    layers = []
    for (x0, y0, x1, y1), t0, kind in elems:
        crop = im[y0:y1, x0:x1].astype(np.float32)
        b = base[y0:y1, x0:x1].astype(np.float32)
        if kind == 'sticker':
            diffm = (np.abs(crop - b).sum(2) > 18).astype(np.uint8)
            if clean is not None:
                diffm = cv2.morphologyEx(diffm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            ff = 1 - diffm; hh, ww = ff.shape
            region = np.zeros_like(ff)
            for (sx, sy) in [(0, 0), (ww - 1, 0), (0, hh - 1), (ww - 1, hh - 1)]:
                if ff[sy, sx] and not region[sy, sx]:
                    tmp = ff.copy(); m2 = np.zeros((hh + 2, ww + 2), np.uint8)
                    cv2.floodFill(tmp, m2, (sx, sy), 2); region |= (tmp == 2)
            a = cv2.GaussianBlur(1 - region.astype(np.float32), (3, 3), 0)
        else:
            a = np.clip(np.abs(crop - b).sum(2) / 25.0, 0, 1)
            a = cv2.GaussianBlur(cv2.dilate(a, np.ones((3, 3), np.uint8)), (3, 3), 0)
        layers.append(dict(box=(x0, y0, x1, y1), t0=t0, kind=kind, rgb=crop, a=a))
    canvas = np.empty((H, W, 3), np.float32); canvas[:] = bg
    sy = max(0, min(230, (H - im.shape[0]) // 2))
    return dict(im=im, base=base, bg=canvas, layers=layers, dur=dur, sy=sy)


def place(dst, rgb, a, x, y, alpha):
    h, w = a.shape
    x0, y0 = int(round(x)), int(round(y))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    ex, ey = min(w, dst.shape[1] - x0), min(h, dst.shape[0] - y0)
    if ex <= sx0 or ey <= sy0: return
    aa = (a[sy0:ey, sx0:ex] * alpha)[..., None]
    reg = dst[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
    reg[:] = reg * (1 - aa) + rgb[sy0:ey, sx0:ex] * aa


def frame(D, t, final=False):
    im, base, layers, SY = D['im'], D['base'], D['layers'], D['sy']
    can = D['bg'].copy()
    slide = (im if final else base).astype(np.float32).copy()
    stick = [L for L in layers if L['kind'] == 'sticker']
    if final:
        for L in stick:
            x0, y0, x1, y1 = L['box']; slide[y0:y1, x0:x1] = base[y0:y1, x0:x1]
    else:
        for L in layers:
            if L['kind'] == 'sticker': continue
            lt = t - L['t0']
            if lt <= 0: continue
            x0, y0, x1, y1 = L['box']; a, rgb = L['a'], L['rgb']; p = ease_out(lt / 0.5); dy = 0
            if L['kind'] == 'up': dy = 40 * (1 - p)
            elif L['kind'] == 'wipe':
                a = a.copy(); a[int(a.shape[0] * p):] = 0; p = 1
            elif L['kind'] == 'wipeh':
                a = a.copy(); a[:, int(a.shape[1] * p):] = 0; p = 1
            place(slide, rgb, a, x0, y0 + dy, p)
    sh = slide.shape[0]; fe = 70
    g = np.ones((sh, 1, 1), np.float32); r = np.linspace(0, 1, fe)[:, None, None]
    g[:fe] = r; g[-fe:] = r[::-1]
    can[SY:SY + sh] = slide * g + can[SY:SY + sh] * (1 - g)
    for L in stick:
        lt = 99 if final else t - L['t0']
        if lt <= 0: continue
        x0, y0, x1, y1 = L['box']
        sc = ease_back(lt / 0.55); idle = max(0, lt - 0.6)
        rot = -14 * (1 - ease_out(lt / 0.6)) + 3 * math.sin(2 * math.pi * idle / 1.8)
        bob = -7 * math.sin(2 * math.pi * idle / 1.4)
        a = L['a']; hh, ww = a.shape; pad = 40
        rgbp = cv2.copyMakeBorder(L['rgb'], pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        ap = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        M = cv2.getRotationMatrix2D(((ww + 2 * pad) / 2, (hh + 2 * pad) * 0.85), rot, max(sc, 0.01))
        rgbp = cv2.warpAffine(rgbp, M, ap.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        ap = cv2.warpAffine(ap, M, ap.shape[::-1])
        place(can, rgbp, ap, x0 - pad, SY + y0 - pad + bob, min(1, lt / 0.12))
    return can


def scene(Ds, i, t):
    cur = frame(Ds[i], t)
    if i == 0 or t >= TRANS: return cur
    prev = frame(Ds[i - 1], Ds[i - 1]['dur'] + t, final=True)
    p = 0.5 - 0.5 * math.cos(math.pi * min(1, t / TRANS)); off = int(W * p)
    out = np.empty_like(cur)
    out[:, :W - off] = prev[:, off:]
    if off: out[:, W - off:] = cur[:, :off]
    return out


def encode(path, frames_iter):
    tmp = path[:-4] + '.part.mp4'
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
        '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    for f in frames_iter: p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0: raise SystemExit('ffmpeg falhou')
    os.replace(tmp, path)


def check(Ds, clean_ok=True):
    """Revisão automática antes de publicar. Devolve a lista de problemas (vazia = ok).
    1) no fim de cada slide, o vídeo tem que bater com o slide do Canva (sem texto duplicado ou faltando);
    2) logo depois da transição, o texto ainda não pode estar na tela (só na capa);
    3) cada figurinha tem que sair inteira."""
    probs = []
    for i, D in enumerate(Ds):
        n = i + 1; im = D['im'].astype(np.float32); SY = D['sy']; hh = im.shape[0]
        smask = np.ones(im.shape[:2], bool)
        for L in D['layers']:
            if L['kind'] == 'sticker':
                x0, y0, x1, y1 = L['box']; smask[max(0, y0 - 50):y1 + 50, max(0, x0 - 50):x1 + 50] = False
        core = np.zeros(im.shape[:2], bool); core[80:hh - 80] = True  # bordas têm degradê de propósito
        m = smask & core
        end = frame(D, D['dur'] - 0.05)[SY:SY + hh]
        d = np.abs(end - im).sum(2)
        bad = (d > 60) & m
        if bad.sum() > 150:
            probs.append(f'slide {n}: fim do slide não bate com o Canva ({int(bad.sum())} px diferentes)')
        # 2) nada pode estar na tela antes da hora: um instante antes de cada elemento entrar,
        #    a área dele no vídeo não pode já mostrar o elemento (texto "fantasma" / duplicado)
        for L in D['layers']:
            if L['t0'] <= 0.05: continue
            x0, y0, x1, y1 = L['box']
            fr = frame(D, L['t0'] - 0.04)[SY + y0:SY + y1, x0:x1]
            ink = L['a'] > 0.6
            if L['kind'] == 'sticker':
                ink &= np.abs(L['rgb'] - D['base'][y0:y1, x0:x1].astype(np.float32)).sum(2) > 40
            if ink.sum() < 30: continue
            dn = np.abs(fr - L['rgb']).sum(2)[ink].mean()      # quão parecido com o elemento
            db = np.abs(fr - D['base'][y0:y1, x0:x1].astype(np.float32)).sum(2)[ink].mean()  # com o fundo
            if dn < db * 0.6:
                what = 'figurinha' if L['kind'] == 'sticker' else 'texto'
                probs.append(f'slide {n}: {what} já aparece antes de entrar (y={y0}), vai ficar duplicado')
        for L in D['layers']:
            if L['kind'] != 'sticker': continue
            x0, y0, x1, y1 = L['box']
            real = (np.abs(im[y0:y1, x0:x1] - D['base'][y0:y1, x0:x1].astype(np.float32)).sum(2) > 40)
            got = L['a'] > 0.5
            if real.sum() and (real & ~got).sum() / real.sum() > 0.03:
                probs.append(f'slide {n}: figurinha cortada ({100 * (real & ~got).sum() / real.sum():.0f}% faltando)')
    return probs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    src, out = args[0], args[1]
    st = json.load(open(args[2])) if len(args) > 2 and os.path.exists(args[2]) else {}
    files = sorted(glob.glob(os.path.join(src, 's*.png')) + glob.glob(os.path.join(src, 's*.jpg')),
                   key=lambda f: int(re.findall(r'(\d+)', os.path.basename(f))[0]))
    bgdir = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--bg=')), None)
    Ds = [prep(f, st.get(str(k + 1)), k == 0, os.path.join(bgdir, os.path.basename(f)) if bgdir else None)
          for k, f in enumerate(files)]
    if '--stills' in sys.argv:
        os.makedirs(out, exist_ok=True)
        for i, D in enumerate(Ds):
            for t in (0.0 if i == 0 else 0.25, D['dur'] - 0.05):
                cv2.imwrite(f'{out}/still_{i + 1}_{t:.2f}.jpg', np.clip(scene(Ds, i, t), 0, 255).astype(np.uint8))
        return
    probs = check(Ds, bgdir is not None)
    if probs:
        print('REVISAO REPROVOU:'); [print(' -', p) for p in probs]
        if '--force' not in sys.argv: raise SystemExit(2)
    else:
        print('revisao ok')
    work = tempfile.mkdtemp(); parts = []
    for i, D in enumerate(Ds):
        pth = os.path.join(work, f'scene{i + 1}.mp4')
        encode(pth, (scene(Ds, i, f / FPS) for f in range(int(round(D['dur'] * FPS)))))
        parts.append(pth)
    with open(os.path.join(work, 'list.txt'), 'w') as fh:
        for pth in parts: fh.write(f"file '{pth}'\n")
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i',
                    os.path.join(work, 'list.txt'), '-c', 'copy', '-movflags', '+faststart', out], check=True)
    shutil.rmtree(work, ignore_errors=True)
    print(f'ok {out} {sum(D["dur"] for D in Ds):.1f}s')


if __name__ == '__main__':
    main()
