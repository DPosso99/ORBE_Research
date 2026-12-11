"""Pruebas de aceptación de la U-Net, la pérdida y los hooks (plan, sección 8).

Ejecutar desde la carpeta raíz del proyecto:   python -m pytest -q
Corren en CPU en menos de un minuto.
"""

import pytest
import torch

from src.losses import IGNORAR, BCEDiceIgnorando
from src.models.unet import (UNet, UNetAtencion, UNetResNet34, UNetResNet34Azar, construir_modelo, contar_parametros,
                             parametros_esperados)
from src.representations.hooks import ObservadorRepresentaciones, extraer_representaciones


@pytest.fixture(autouse=True)
def semilla():
    torch.manual_seed(0)


# ---------------------------------------------------------------- modelo
@pytest.mark.parametrize("base", [8, 32, 64])
def test_recuento_de_parametros_coincide_con_la_cuenta_a_mano(base):
    modelo = UNet(3, 1, base)
    assert contar_parametros(modelo) == parametros_esperados(3, 1, base)


def test_salida_conserva_el_tamano_incluso_si_no_es_cuadrada():
    modelo = construir_modelo("unet", base_filters=8)
    x = torch.randn(2, 3, 64, 96)
    assert modelo(x).shape == (2, 1, 64, 96)


def test_rechaza_tamanos_que_no_son_multiplo_de_16():
    with pytest.raises(ValueError):
        UNet(base_filters=8)(torch.randn(1, 3, 60, 64))


def test_nombres_de_capas_publicados_existen():
    nombres = dict(UNet(base_filters=8).named_modules())
    for capa in ["enc1", "enc2", "enc3", "enc4", "bottleneck", "dec4", "dec3", "dec2", "dec1", "head", *UNet.puntos_hook]:
        assert capa in nombres


def test_resoluciones_por_nivel():
    modelo = UNet(base_filters=8)
    formas = {}
    with ObservadorRepresentaciones(modelo, ["enc1", "enc4", "bottleneck", "dec4", "dec1.fusion"]) as obs:
        modelo(torch.randn(1, 3, 64, 64))
    formas = obs.formas
    assert formas["enc1"] == (8, 64, 64)
    assert formas["enc4"] == (64, 8, 8)
    assert formas["bottleneck"] == (128, 4, 4)
    assert formas["dec4"] == (64, 8, 8)
    assert formas["dec1.fusion"] == (16, 64, 64)  # 8 del salto + 8 de la subida


# ---------------------------------------------------------------- ORBE-U (compuertas de atención)
@pytest.mark.parametrize("base", [8, 32])
def test_orbe_u_parametros_coinciden_con_la_cuenta_a_mano(base):
    modelo = construir_modelo("unet_atencion", base_filters=base)
    assert isinstance(modelo, UNetAtencion)
    assert contar_parametros(modelo) == parametros_esperados(3, 1, base, atencion=True)
    if base == 32:
        assert contar_parametros(UNet(3, 1, 32)) == 7_763_041
        assert contar_parametros(modelo) == 7_851_293          # +88 252, el número del documento


def test_la_unet_de_referencia_no_cambia():
    """Mismos nombres y formas de pesos que antes: los best.pt de las 5 semillas siguen cargando."""
    ref, orbe = UNet(base_filters=8).state_dict(), UNetAtencion(base_filters=8).state_dict()
    assert not any("compuerta" in k for k in ref)
    sin_compuertas = {k: v.shape for k, v in orbe.items() if "compuerta" not in k}
    assert sin_compuertas == {k: v.shape for k, v in ref.items()}
    UNetAtencion(base_filters=8).load_state_dict(ref, strict=False)   # la parte común es intercambiable
    assert UNet(base_filters=8).config == {"in_channels": 3, "out_channels": 1, "base_filters": 8}


def test_orbe_u_conserva_nombres_observados_y_publica_los_mapas_alfa():
    modelo = UNetAtencion(base_filters=8).eval()
    nombres = dict(modelo.named_modules())
    assert all(c in nombres for c in UNet.puntos_hook + UNetAtencion.compuertas)
    with ObservadorRepresentaciones(modelo, UNetAtencion.compuertas, guardar_mapas=2) as obs:
        salida = modelo(torch.randn(2, 3, 64, 96))
    assert salida.shape == (2, 1, 64, 96)
    tamanos = {"dec4": (8, 12), "dec3": (16, 24), "dec2": (32, 48), "dec1": (64, 96)}
    for c in UNetAtencion.compuertas:
        alfa = torch.cat(obs.mapas[c])
        assert alfa.shape == (2, 1, *tamanos[c.split(".")[0]])
        assert 0.0 <= float(alfa.min()) and float(alfa.max()) <= 1.0   # sigmoide (guardada en float16)
        assert float(alfa.float().std()) > 0                            # no es constante: depende del píxel


def test_compuerta_multiplica_el_salto_y_recibe_gradiente():
    modelo = UNetAtencion(base_filters=8)
    x = torch.randn(2, 3, 32, 32)
    modelo(x).mean().backward()
    for nivel in ("dec1", "dec4"):
        g = getattr(modelo, nivel).compuerta
        assert g.psi[1].weight.grad is not None and g.psi[1].weight.grad.abs().sum() > 0
        assert g.w_salto[0].weight.grad.abs().sum() > 0 and g.w_guia[0].weight.grad.abs().sum() > 0
    compuerta = modelo.dec1.compuerta.eval()
    salto, guia = torch.randn(1, 8, 16, 16), torch.randn(1, 8, 16, 16)
    alfa = compuerta.mapa(compuerta.psi(compuerta.w_guia(guia) + compuerta.w_salto(salto)))
    assert torch.allclose(compuerta(salto, guia), salto * alfa)


def test_orbe_u_memoriza_un_lote_pequeno():
    n, h = 4, 32
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(h), indexing="ij")
    centros = torch.tensor([[10, 10], [20, 12], [12, 22], [22, 22]])
    y = torch.stack([((yy - cy) ** 2 + (xx - cx) ** 2 < 36).long() for cy, cx in centros])
    x = torch.randn(n, 3, h, h) * 0.3 + y.unsqueeze(1).float()
    modelo = UNetAtencion(base_filters=8)
    opt = torch.optim.AdamW(modelo.parameters(), lr=3e-3)
    f = BCEDiceIgnorando()
    for _ in range(150):
        opt.zero_grad()
        perdida = f(modelo(x), y)
        perdida.backward()
        opt.step()
    assert perdida.item() < 0.1


# ---------------------------------------------------------------- HYP-I4-04 (encoder ResNet-34)
_RESNET_A_NUESTRO = {"conv1.": "enc2.0.", "bn1.": "enc2.1.", "layer1.": "enc3.1.", "layer2.": "enc4.", "layer3.": "bottleneck."}


def test_resnet34_formas_nombres_y_multiplo():
    modelo = UNetResNet34Azar(base_filters=8).eval()
    assert all(c in dict(modelo.named_modules()) for c in UNet.puntos_hook)
    with ObservadorRepresentaciones(modelo, UNet.puntos_hook) as obs:
        salida = modelo(torch.randn(2, 3, 64, 96))
    assert salida.shape == (2, 1, 64, 96)
    assert obs.formas == {"enc1": (8, 64, 96), "enc4": (128, 8, 12), "bottleneck": (256, 4, 6),
                          "dec1.fusion": (16, 64, 96), "dec1": (8, 64, 96)}
    with pytest.raises(ValueError):
        modelo(torch.randn(1, 3, 60, 96))


def test_el_encoder_es_la_resnet34_de_torchvision():
    """Cada peso de conv1 … layer3 de torchvision tiene su lugar en nuestro encoder, y nada más sobra."""
    from torchvision.models import resnet34

    torch.manual_seed(0)
    ref = resnet34(weights=None).state_dict()
    traducido = {}
    for k, v in ref.items():
        for viejo, nuevo in _RESNET_A_NUESTRO.items():
            if k.startswith(viejo):
                traducido[nuevo + k[len(viejo):]] = v
    modelo = UNetResNet34Azar(base_filters=8)
    faltan, sobran = modelo.load_state_dict(traducido, strict=False)
    assert not sobran                                            # todo lo de la ResNet encaja
    assert all(k.startswith(("enc1.", "dec", "head.")) for k in faltan)   # lo demás es nuestro decoder
    assert torch.equal(modelo.enc4[0].conv1.weight, ref["layer2.0.conv1.weight"])
    assert not any(k.startswith(("layer4", "fc")) for k in modelo.state_dict())


def test_resnet34_pide_los_pesos_de_imagenet(monkeypatch):
    import torchvision.models as tvm

    pedidos = []
    original = tvm.resnet34
    monkeypatch.setattr(tvm, "resnet34", lambda weights=None: pedidos.append(weights) or original(weights=None))
    m1 = construir_modelo("unet_resnet34", base_filters=8)
    m2 = construir_modelo("unet_resnet34_azar", base_filters=8)
    assert pedidos == [tvm.ResNet34_Weights.IMAGENET1K_V1, None]
    assert isinstance(m1, UNetResNet34) and m1.config["preentrenado"] and not m2.config["preentrenado"]


def test_resnet34_parametros_con_32_filtros():
    from torchvision.models import resnet34

    r = resnet34(weights=None)
    encoder = sum(p.numel() for parte in (r.conv1, r.bn1, r.layer1, r.layer2, r.layer3) for p in parte.parameters())
    f = 32

    def doble(ci, co):
        return 9 * ci * co + 9 * co * co + 4 * co

    def subida(ci, co, cs):
        return 4 * ci * co + co + doble(cs + co, co)

    resto = doble(3, f) + subida(256, 8 * f, 128) + subida(8 * f, 4 * f, 64) + subida(4 * f, 2 * f, 64)
    resto += subida(2 * f, f, f) + f + 1
    modelo = UNetResNet34Azar(base_filters=f)
    assert contar_parametros(modelo) == encoder + resto == 10_598_561   # el número del documento


def test_resnet34_aprende_un_lote_pequeno():
    """Aprende más lento que la U-Net en este juguete: la salida de layer3 no está normalizada y
    arranca con logits grandes (pérdida inicial ~3). Con 600 pasos llega a ~0,07; aquí basta
    comprobar que baja con claridad en 200."""
    n, h = 4, 64
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(h), indexing="ij")
    centros = torch.tensor([[20, 20], [40, 24], [24, 44], [44, 44]])
    y = torch.stack([((yy - cy) ** 2 + (xx - cx) ** 2 < 144).long() for cy, cx in centros])
    torch.manual_seed(1)
    x = torch.randn(n, 3, h, h) * 0.3 + y.unsqueeze(1).float()
    torch.manual_seed(0)
    modelo = UNetResNet34Azar(base_filters=8)
    opt = torch.optim.AdamW(modelo.parameters(), lr=3e-3)
    f = BCEDiceIgnorando()
    historia = []
    for _ in range(200):
        opt.zero_grad()
        perdida = f(modelo(x), y)
        perdida.backward()
        opt.step()
        historia.append(perdida.item())
    assert historia[-1] < 0.2 * historia[0] and historia[-1] < 0.6


# ---------------------------------------------------------------- pérdida
def _objetivo_con_frontera(b=2, h=32, w=32):
    y = torch.zeros(b, h, w, dtype=torch.long)
    y[:, 8:24, 8:24] = 1
    y[:, 7, 7:25] = IGNORAR  # franja ambigua
    return y


def test_prediccion_perfecta_da_perdida_casi_cero():
    y = _objetivo_con_frontera()
    logits = torch.where(y == 1, 20.0, -20.0).float().unsqueeze(1)
    assert BCEDiceIgnorando()(logits, y).item() < 1e-3


def test_gradiente_es_cero_en_la_frontera():
    y = _objetivo_con_frontera()
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    BCEDiceIgnorando()(logits, y).backward()
    grad = logits.grad.squeeze(1)
    assert torch.all(grad[y == IGNORAR] == 0)
    assert grad[y != IGNORAR].abs().sum() > 0


def test_lo_que_se_predice_en_la_frontera_no_cambia_la_perdida():
    y = _objetivo_con_frontera()
    logits = torch.randn(2, 1, 32, 32)
    otro = logits.clone()
    otro[(y == IGNORAR).unsqueeze(1)] = 50.0
    f = BCEDiceIgnorando()
    assert torch.isclose(f(logits, y), f(otro, y))


def test_mascara_vacia_da_perdida_y_gradientes_finitos():
    y = torch.zeros(1, 32, 32, dtype=torch.long)
    logits = torch.full((1, 1, 32, 32), -20.0, requires_grad=True)
    perdida = BCEDiceIgnorando()(logits, y)
    perdida.backward()
    assert perdida.item() < 1e-3  # acertar "no hay animal" no se castiga
    assert torch.isfinite(logits.grad).all()


# ---------------------------------------------------------------- hooks
def test_hooks_no_cambian_la_salida_y_se_retiran():
    modelo = UNet(base_filters=8).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        sin = modelo(x)
        with ObservadorRepresentaciones(modelo) as obs:
            con = modelo(x)
    assert torch.equal(sin, con)
    assert all(len(m._forward_hooks) == 0 for m in modelo.modules())
    assert set(obs.resumenes) == set(UNet.puntos_hook)


def test_extraccion_es_determinista_y_devuelve_el_modo_original():
    modelo = UNet(base_filters=8).train()
    x = torch.randn(4, 3, 32, 32)
    ids = [f"img_{i}" for i in range(4)]
    r1, _ = extraer_representaciones(modelo, x, ids, run_id="prueba", epoca=0, lote=3)
    r2, mapas = extraer_representaciones(modelo, x, ids, run_id="prueba", epoca=0, lote=4, guardar_mapas=2)
    assert modelo.training
    assert len(r1) == 4 * len(UNet.puntos_hook)
    for a, b in zip(r1, r2):
        assert a["layer"] == b["layer"] and a["image_id"] == b["image_id"]
        assert torch.allclose(torch.tensor(a["mean"]), torch.tensor(b["mean"]), atol=1e-6)
    assert mapas["enc1"].shape == (2, 8, 32, 32)
    fila = r1[0]
    assert len(fila["mean"]) == fila["n_channels"] and 0.0 <= fila["activation_sparsity"] <= 1.0


# ---------------------------------------------------------------- aprendizaje
def test_memoriza_un_lote_pequeno():
    """Prueba de sobreajuste: si no puede memorizar 4 imágenes, algo está mal conectado."""
    n, h = 4, 32
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(h), indexing="ij")
    centros = torch.tensor([[10, 10], [20, 12], [12, 22], [22, 22]])
    y = torch.stack([((yy - cy) ** 2 + (xx - cx) ** 2 < 36).long() for cy, cx in centros])
    x = torch.randn(n, 3, h, h) * 0.3 + y.unsqueeze(1).float()
    modelo = UNet(base_filters=8)
    opt = torch.optim.AdamW(modelo.parameters(), lr=3e-3)
    f = BCEDiceIgnorando()
    for _ in range(150):
        opt.zero_grad()
        perdida = f(modelo(x), y)
        perdida.backward()
        opt.step()
    assert perdida.item() < 0.1
