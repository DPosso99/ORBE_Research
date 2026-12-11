"""U-Net de referencia de ORBE-U (Oxford-IIIT Pet, perros).

Qué cambia frente al artículo original (Ronneberger et al., 2015) y por qué
--------------------------------------------------------------------------
1. Convoluciones con relleno (padding=1). En el artículo eran "válidas": cada
   convolución 3 × 3 recortaba 2 píxeles y la salida (388 × 388) era menor que la
   entrada (572 × 572). Con relleno, la salida tiene el mismo H × W que la entrada,
   así que no hay que recortar los saltos ni hacer mosaicos con bordes espejados.
   Las fotos de Oxford tienen tamaños distintos, y así basta con rellenar hasta un
   múltiplo de 16. El costo es que los píxeles del borde ven ceros en su
   vecindario; se acepta porque el animal casi nunca toca el borde de la foto.
2. BatchNorm después de cada convolución. Estabiliza el entrenamiento con
   lotes de 8 y permite lr = 1e-3 con AdamW. Como BatchNorm ya resta la media,
   el sesgo de la convolución sobra (bias=False).
3. Una sola salida (logit de "animal") en lugar de dos canales con softmax.
   Para segmentación binaria es equivalente y encaja con BCE + Dice.
4. Sin dropout. El artículo lo usaba al final del encoder; aquí la regulación
   viene del aumento de datos y del early stopping, igual para ambos modelos.

Lo que se conserva: 4 niveles de bajada con max-pooling 2 × 2, el doble de
filtros por nivel (64, 128, 256, 512, 1024 con base 64), subida con convolución
transpuesta 2 × 2 y saltos que CONCATENAN el mapa del encoder con el de la subida.

Nombres de capas (los usan los hooks y las demás líneas del equipo)
-------------------------------------------------------------------
    enc1 … enc4   bloques del encoder (antes de cada pooling)
    bottleneck    cuello de botella, a 1/16 de la resolución
    dec4 … dec1   bloques del decoder
    decN.fusion   punto donde el salto de encN se concatena con la subida
    head          convolución 1 × 1 que produce el logit

ORBE-U: compuertas de atención en los saltos ("unet_atencion")
---------------------------------------------------------------
Hipótesis HYP-I4-01 (cuadernos 05 y 06): la U-Net se desborda al fondo y el salto
de enc1 trae al decoder una separación por color que no ayuda, mientras que las
capas profundas sí saben qué es perro. ORBE-U deja que la señal profunda decida qué
partes de cada salto pasan: una compuerta de atención aditiva (Oktay et al., 2018)
en cada uno de los 4 saltos, y nada más cambia.

    α = σ(BN(ψ(ReLU(BN(W_g · g) + BN(W_x · x)))))        salida = α ⊙ x

    x   salto del encoder (C canales)
    g   lo que sube del decoder, ya al tamaño del salto (C canales)
    W_g, W_x  convoluciones 1 × 1 de C a C/2 canales, sin sesgo (BN después)
    ψ   convolución 1 × 1 de C/2 a 1 canal

Se usa g ya subido al tamaño del salto (la forma más común en 2D); el artículo lo
toma un nivel más abajo y re-escala α. Cada compuerta suma C² + 2,5·C + 3
parámetros: con 32 filtros base, +88 252 (+1,1 %). Los nombres de capa observados
son los mismos de la U-Net, y cada mapa α se llama "decN.compuerta.mapa".
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DobleConv(nn.Module):
    """(Conv 3 × 3 → BatchNorm → ReLU) dos veces. Conserva H × W."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.bloque = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bloque(x)


class CompuertaAtencion(nn.Module):
    """Compuerta de atención aditiva para un salto (Oktay et al., 2018).

    Recibe el salto x (c_salto canales) y la guía g (c_guia canales, mismo H × W) y
    devuelve x · α, con α ∈ (0, 1) de forma B × 1 × H × W. `mapa` es la sigmoide:
    engancharle un hook ("decN.compuerta.mapa") da el mapa α.
    """

    def __init__(self, c_salto: int, c_guia: int, c_inter: int | None = None) -> None:
        super().__init__()
        c_inter = c_inter or max(c_salto // 2, 1)
        self.w_guia = nn.Sequential(nn.Conv2d(c_guia, c_inter, kernel_size=1, bias=False), nn.BatchNorm2d(c_inter))
        self.w_salto = nn.Sequential(nn.Conv2d(c_salto, c_inter, kernel_size=1, bias=False), nn.BatchNorm2d(c_inter))
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(c_inter, 1, kernel_size=1), nn.BatchNorm2d(1))
        self.mapa = nn.Sigmoid()

    def forward(self, salto: torch.Tensor, guia: torch.Tensor) -> torch.Tensor:
        alfa = self.mapa(self.psi(self.w_guia(guia) + self.w_salto(salto)))
        return salto * alfa


class Subida(nn.Module):
    """Un nivel del decoder: subir, concatenar el salto y fusionar.

    1. ConvTranspose 2 × 2 con stride 2: duplica H y W y reduce los canales a la mitad.
    2. Concatenar con el mapa del encoder del mismo nivel (el salto).
    3. DobleConv sobre la concatenación.

    `fusion` es una identidad: no cambia nada, pero da un nombre ("decN.fusion")
    al tensor concatenado para poder engancharle un hook.

    Con atencion=True (ORBE-U), antes de concatenar, el salto pasa por una
    CompuertaAtencion guiada por lo que sube. Con atencion=False el módulo es
    idéntico al de la U-Net de referencia (mismos pesos y nombres).

    c_salto: canales del salto; por defecto c_out, como en la U-Net. El encoder
    ResNet-34 entrega saltos con otro número de canales.
    """

    def __init__(self, c_in: int, c_out: int, atencion: bool = False, c_salto: int | None = None) -> None:
        super().__init__()
        c_salto = c_salto or c_out
        self.up = nn.ConvTranspose2d(c_in, c_out, kernel_size=2, stride=2)
        self.compuerta = CompuertaAtencion(c_salto, c_out) if atencion else None
        self.fusion = nn.Identity()
        self.conv = DobleConv(c_salto + c_out, c_out)

    def forward(self, x: torch.Tensor, salto: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if self.compuerta is not None:
            salto = self.compuerta(salto, x)
        x = self.fusion(torch.cat([salto, x], dim=1))
        return self.conv(x)


class UNet(nn.Module):
    """U-Net de 4 niveles. Entrada B × C × H × W, con H y W múltiplos de 16.

    Devuelve logits B × K × H × W sin sigmoide (la pérdida la aplica).
    """

    # Puntos de observación acordados en el plan (sección 7).
    puntos_hook = ["enc1", "enc4", "bottleneck", "dec1.fusion", "dec1"]
    multiplo = 16  # 2^4 por los 4 poolings

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 64,
                 atencion: bool = False) -> None:
        super().__init__()
        f = base_filters
        self.config = {"in_channels": in_channels, "out_channels": out_channels, "base_filters": f}
        if atencion:
            self.config["atencion"] = True

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = DobleConv(in_channels, f)      # H
        self.enc2 = DobleConv(f, 2 * f)            # H/2
        self.enc3 = DobleConv(2 * f, 4 * f)        # H/4
        self.enc4 = DobleConv(4 * f, 8 * f)        # H/8
        self.bottleneck = DobleConv(8 * f, 16 * f)  # H/16

        self.dec4 = Subida(16 * f, 8 * f, atencion)          # H/8
        self.dec3 = Subida(8 * f, 4 * f, atencion)           # H/4
        self.dec2 = Subida(4 * f, 2 * f, atencion)           # H/2
        self.dec1 = Subida(2 * f, f, atencion)               # H
        self.head = nn.Conv2d(f, out_channels, kernel_size=1)

        self._inicializar()

    def _inicializar(self) -> None:
        # He (Kaiming) normal para capas seguidas de ReLU: mantiene la varianza de
        # las activaciones estable a lo largo de la profundidad.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % self.multiplo or w % self.multiplo:
            raise ValueError(
                f"H y W deben ser múltiplos de {self.multiplo}; llegó {h} × {w}. "
                "Rellena la imagen antes de pasarla al modelo."
            )
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


class UNetAtencion(UNet):
    """ORBE-U: la U-Net de referencia con una compuerta de atención en cada salto."""

    compuertas = ["dec4.compuerta.mapa", "dec3.compuerta.mapa", "dec2.compuerta.mapa", "dec1.compuerta.mapa"]

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 64) -> None:
        super().__init__(in_channels, out_channels, base_filters, atencion=True)


class UNetResNet34(nn.Module):
    """HYP-I4-04: la U-Net con las primeras capas de una ResNet-34 como encoder.

    Hipótesis: el límite de la U-Net está en lo que extrae su encoder (REP-I4-02,
    RES-I4-01). Se cambia el encoder y nada más: el decoder, la cabeza, los nombres
    de capa observados y el protocolo son los de la U-Net de referencia.

        enc1        DobleConv 3 → f, resolución completa, SIN preentrenar
                    (la ResNet no tiene un mapa a resolución completa para el salto)
        enc2        conv1 + bn1 + relu de la ResNet            1/2   64 canales
        enc3        maxpool + layer1                           1/4   64
        enc4        layer2                                     1/8   128
        bottleneck  layer3                                     1/16  256
        dec4…dec1   Subida como en la U-Net (salidas 8f, 4f, 2f, f), con los
                    canales de salto de la ResNet

    Se descarta layer4 (1/32) para conservar 4 niveles y el múltiplo de 16, y así el
    encoder queda de un tamaño parecido al de la U-Net.

    preentrenado=True carga los pesos IMAGENET1K_V1 de torchvision (se descargan la
    primera vez, 83 MB); False deja la misma red con pesos al azar (control).
    """

    puntos_hook = UNet.puntos_hook
    multiplo = 16

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 64,
                 preentrenado: bool = True) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError("El encoder ResNet-34 espera imágenes RGB (3 canales)")
        from torchvision.models import ResNet34_Weights, resnet34

        f = base_filters
        self.config = {"in_channels": in_channels, "out_channels": out_channels, "base_filters": f,
                       "encoder": "resnet34", "preentrenado": preentrenado}
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if preentrenado else None)
        self.enc1 = DobleConv(in_channels, f)                 # H
        self.enc2 = nn.Sequential(r.conv1, r.bn1, r.relu)     # H/2,  64
        self.enc3 = nn.Sequential(r.maxpool, r.layer1)        # H/4,  64
        self.enc4 = r.layer2                                  # H/8,  128
        self.bottleneck = r.layer3                            # H/16, 256

        self.dec4 = Subida(256, 8 * f, c_salto=128)           # H/8
        self.dec3 = Subida(8 * f, 4 * f, c_salto=64)          # H/4
        self.dec2 = Subida(4 * f, 2 * f, c_salto=64)          # H/2
        self.dec1 = Subida(2 * f, f, c_salto=f)               # H
        self.head = nn.Conv2d(f, out_channels, kernel_size=1)

        # Kaiming solo en lo que no viene de la ResNet (la ResNet trae sus pesos de
        # ImageNet, o la inicialización propia de torchvision en el control).
        for parte in (self.enc1, self.dec4, self.dec3, self.dec2, self.dec1, self.head):
            for m in parte.modules():
                if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % self.multiplo or w % self.multiplo:
            raise ValueError(
                f"H y W deben ser múltiplos de {self.multiplo}; llegó {h} × {w}. "
                "Rellena la imagen antes de pasarla al modelo."
            )
        e1 = self.enc1(x)
        e2 = self.enc2(x)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


class UNetResNet34Azar(UNetResNet34):
    """Control de HYP-I4-04: la misma red que UNetResNet34, sin pesos de ImageNet."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 64) -> None:
        super().__init__(in_channels, out_channels, base_filters, preentrenado=False)


# ---------------------------------------------------------------------------
# Registro de modelos: la configuración solo cambia el campo "modelo".
# ---------------------------------------------------------------------------
MODELOS = {"unet": UNet, "unet_atencion": UNetAtencion,
           "unet_resnet34": UNetResNet34, "unet_resnet34_azar": UNetResNet34Azar}


def construir_modelo(nombre: str, in_channels: int = 3, out_channels: int = 1, base_filters: int = 64) -> nn.Module:
    if nombre not in MODELOS:
        raise KeyError(f"Modelo desconocido: {nombre!r}. Disponibles: {sorted(MODELOS)}")
    return MODELOS[nombre](in_channels=in_channels, out_channels=out_channels, base_filters=base_filters)


def contar_parametros(modelo: nn.Module, solo_entrenables: bool = True) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad or not solo_entrenables)


def parametros_esperados(in_channels: int = 3, out_channels: int = 1, base_filters: int = 64,
                         atencion: bool = False) -> int:
    """Recuento analítico, para verificar la implementación a mano.

    DobleConv(c_in, c_out) sin sesgo:   9·c_in·c_out + 9·c_out² + 4·c_out   (dos BN de 2·c_out)
    ConvTranspose 2 × 2 con sesgo:      4·c_in·c_out + c_out
    Cabeza 1 × 1 con sesgo:             f·K + K
    Compuerta con C canales (F = C/2):  W_g y W_x: 2·(C·F + 2F); ψ: F + 1; BN de ψ: 2
                                        = C² + 2,5·C + 3 con F = C/2
    """

    def doble(ci: int, co: int) -> int:
        return 9 * ci * co + 9 * co * co + 4 * co

    def subida(ci: int, co: int) -> int:
        return 4 * ci * co + co + doble(2 * co, co)

    f = base_filters
    total = doble(in_channels, f) + doble(f, 2 * f) + doble(2 * f, 4 * f) + doble(4 * f, 8 * f)
    total += doble(8 * f, 16 * f)
    total += subida(16 * f, 8 * f) + subida(8 * f, 4 * f) + subida(4 * f, 2 * f) + subida(2 * f, f)
    total += f * out_channels + out_channels
    if atencion:
        for c in (8 * f, 4 * f, 2 * f, f):
            inter = max(c // 2, 1)
            total += 2 * (c * inter + 2 * inter) + inter + 1 + 2
    return total
