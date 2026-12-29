"""polynomials exported by earlier versions must remain usable"""

import base64
import zlib

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    load_pickle,
)
from multivar_horner.classes import horner_poly
from multivar_horner.classes.factorisation_data import FactorisedNode

X = np.array([-2.0, 3.0, 1.0])

# created with version 3.3.0: poly_class([5.0, 1.0, 2.0, 3.0],
# [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]], rectify_input=True, keep_tree=True,
# compute_representation=True).export_pickle(path), compressed with zlib and encoded as base85
HEURISTIC = (
    "c-pO3&u<$=6y6_B;-rq#CbWtusFn(n1Co`bEv2ZTQLRGCVhgnwq$*mi*OR^t>)mC4gam;ELbwT<Tc`g("
    "Z#`5TP(l3@_!oLW;>HDu1B%pBd9$-?uaiycgj%v^XZOwQd*AoHH_zV{9z30t;txIFiR{qYFnk?c-ywd@"
    "w2dGjK}}3`&$YK0on47%jl}jdyy>_d%dpvfHupVie#@$Ka?LP9*S7*Av|NYLw-4HRkKOAlB*Ix}nIB~z"
    "+;ZJ8v->#N^jwEHVZi7aC+c`xHQjW5Qj6bW_`ZQ|mUN$(t`mfQWb(yyB(`L9%xMdg`%II5WOcd4?y*~}"
    "s>xbGQ@aeN=tw)<@(5p~L>Jl4ws@{m`6_ERo1eVEPyC}vA#3f_=cUX?#jl)PE6FJD`7&HaPezXQWkmFT"
    "FsrNzWjMvXf|=AO6(?tR>LoeZPfgbEx0HotK_1$I&`AVE@3?}%fN2GU2k*EZUXN0>ZFLyNT{OY6+dgp^"
    "jM7sB)HK~T$xt&Y2xau#fm$NAM|@<iblWs+!xy_{*~OO<C*XR}Bw9@2VNjx@LA(Tw;cOB`7ek}t8-|TY"
    "TJ23-5_J*W2?zaJ(789<=jrQ4K>A7@bQ(_NpdKp$v3g6%@R>LE(5~dtrwGW4DSfYuI=HB*a7i11_i(%n"
    "SJGgv!ZK*kI3zYDjcr!W#3E&4IwYQ>dpcY!3dW)yJr+5QrIh965dS6d?qmBd*29CuZ5iE`h1*R!(UW1o"
    "^7o#liuHcKpuih><)oMmgN})e;?)7JrAS=Im)7CNKo-DFP3GD+XbFr!@1^VxEvMIdoP-P-bY`INruVPJ"
    "xii9ZXOSHN_aStX!R?3-^VE`s9UkVdd4xzRSwTD=L{P~?P>B(QCp+*fG~l-ck*Nf&uSr|?-LLZ4RRp`O"
    "h3s+hP401_$b#7!2az9c=f7~3B*#(QM5iBRG!i?Gxx*cWhZy3n0gs#TWIG!HJUwC-{U0`uR{(~kRNYJI"
    "5-m5918m<}QWgh>-p`>b{0z?sogUPGoU*F|Zh|sU^JD;j=AX_;jw%aI;qQY@q#l90yl%fbzNBHR-f^-o"
    "r`}0Juq5qasW}Xo1%XsSl4bcIG*g?NxCES|hr_u<r-U}@t`iy-_9H?hi0}G2+=_#?ER=CF?S?X<S$`94"
    "3_9caF7__r)*|XfPkIsD0ufp1V&{SA{DLED2>!rPiRkHp73t2n22BTR54YcUi*Fi4tuCWwA6sC(-{!zB"
    "offmWm(^|J+zo+gMLPZkA)X%kgs^Qo5d}myb%LfiJ7c;XFA52E#-2|CY^p@ty-iD|OV-vb(~A4h9Mm<r"
    "8`rnBm!4h~LHujWV*KY?qJ(5#To%nQiA>vS6T{Kl<Sus>Zmi$K(Cfw9cb<Ll`KRN{qOzTU(<r+FQar|G"
    "N6Q^!)9N5Qy=5FTwbu%kLN^?EicUu_ak^eCWUDFf%n`RX!tGl|%O-h<NU_l4yg+gW@uVN$IgcIm(&g2P"
    "SKXYeELAr3g-W&mvrwDITZ?m*cPoqW<pq9uLEKHJmumC)XJv!<EjJ)|ijV7ftOM5o`>FWO4<pZiZ+`eM"
    "S9k3{->$8C"
)
OPTIMAL = (
    "c-q}r?T-^h7~hxPwZ(f2aD-r@4X8OJIqnK5A%G+`##pJyDIp=}x^3r}UAMdIzMOZ4iyA|{Ugm>_0mKOY"
    "CHl$4@XgPD^B*uKm>56lGc&vG_JzJ22O68SJ3IUAGdsWM_dN5P?Wd`mcMnMXLk`tKD==1dPs5I9BX7Q9"
    ">AsKrd2y<_j<rt7)35Wh^O5ZZ=(L@hp<8dc0lh&Fe@06ibdF4}=#{|n3||in$EM`@hdJ-C+YfGxnr^+8"
    "?7rwYN#AM5WxYOKrgKG!?6bp~yFRZ~91qR&VRX;a;Zeu^if-v1+)2i`4IHb%x{Fwk5+0|G%`fOh@Szg<"
    "G%b}%Z~P4({!^3!S}vqyz=hVqrcR3zp2o9<l#=L@MOV^F>FPpcvf}uGhI}@$08y~m4a1*o4UhNr7(9~}"
    "aS?vVY#UHo4e5U9A$Tk@vl3d?x)xpk7***e$)Yvav5_746i<=~%|jIcEbzh#0}{`Wv|SY_-2fNYX+bVi"
    "@i1~RRaEN~&o&ARQsSe+SB~0Bbd)>36rP*RgtqZvh_u!dK$!4x{1O`npNvOQuk$e`<j9{I-QR5~3(J%|"
    "v;{y8@z!dNV5U!tDVQ+yI4-ouh*~vj6r!G~V8g0<2zdAGL&=XU7kNG<(-%Ag@D0}A4pE5muL?pkK4z^|"
    "Yf-~UcPYL^Cfn>{E0RGLsx{#_x;6gg-h1Eu`bnM9;YcBqNd|js{K7TLFCxE8(u_WNqsqp@D8ANm5t6h~"
    "&GX^GqIrFpkBi^uNrK0FXI9CnqE=>M@Q)Y3dU2DC3qCR4KU1e<mkpMSoMaT7%|^~z>EGe$sbvb@_|(+o"
    ")FSsd-yKCI=G}fd!8IwtH6H!5J?S($Nrs>iz6kmJ4&>*%C9-Q(w}90~b<L+Gk{0N&<^<M#tx2Q?nTp#Q"
    "rx3-fWKVnUM*U7$hjbZZz~;efN0948O#b(g!?#NKb_svoz<2N}{wA9CbgNuxp7RmF(d9G+Cr~KMi^)2D"
    "tw)`PfhAcM)n|_l01xN;NAbWiyN^8+FX&Dy6}s~hLLlSC2KL}^5D*XAq86_ZiQ2EnZc@G6^o^w25y>HP"
    "KoL>M$bHMHB&>ESlK9)lKwV|Dq*n$^7C+dbxqkm}Cc(3ECgJ=2*d|yyD%%wN!bogWM`oMSqi#sUvrTz~"
    "+K~v+cFC4{B(kZ)%{QKj`lROCk8Duy29iyd5@Z7*5$lD7G619!6g(P3=YfowSmNSYsD*_1&VqJAw$H>m"
    "XwOWn@+dw)vdtwDF7YX}Q+BQgXNT0#aiqtGjI<g@`Z=Yees&(^C&ThywMNBD#gw1`zAUsPzLJPek121B"
    "FOZ*aGG(ayWqfsmnm>TYxYx(VM$@E20Jh?6-i2G5p*F9>S#-_ZgmzIe8*ni1u%9i~A@_)791vw&;!f(Z"
    "xIJcx(v^BkiS+9ocMu=OfL&UnFry^ONOK;yVIF3kA=m}4%;D{zxByyVK%;&&uQclVD#y4_D5GJ$gC$)C"
    "tmQsfgG2K-@D`<65=1COQ|F^?TvsWY68n2C*5VBFF1V!x+)6v#DudU208K=8w@Y*`^I77kMFk1#6tmWc"
    "DAKAZz-pfw9h*cYnh$`dIS8F8wIl|vx7TW(_RSoINqz<AT^iwkwF4V02uh<CrB-qbxf+ZlCx@G!JgNq0"
    "az|*%e)MYJ+(=z=v*&6Gn;Y}y&az37x<CIlX}?26l6NXuMxNgGi6jlIQ*HYekdl5_#<!NKc^UxH`DmMi"
    "!IZX@mD1oPt1nc;UW^wiX}E<->R6~s`bc}lA>_N1SQ|Ld@Ni=y0-*iE0TH-Frp0<$aO^-gY~(fHSDFXm"
    "o~AzeiT$uO&}32>k(v0dX<}J5b8Hl{$MqZ+dBJ)fmPajmxxT^G<pEY-Ksnywg@Zw5{wbOYEKYL@Z>k}g"
    "ZF3P11y0PI%Cu3J@@Ia5ZFNefJjV&N))s?Lo$MAJ{9U$YA^U28X)#N(A0Xsvfrk*?B)dW%X%!8DDV*)A"
    "I5js6kme!RLq6<X#9t4aWTN7rl@+66i1+5*p()CBt_oKMs=}OL$KG?|`1>mnU83{MIq|9-g%!)FBHh-i"
    "=qh_y5CJDtCIXhO{Br8@o7r<BS@QT4&@%-LNHcnpshYmVUca_(W3Z{sKMN)TCuqCcxk+Yk=>e50;OQB9"
    "*+RYME5&r@2?7CV2aFW19CBR$%*)F;cW&))?o4h?Tg=U^X~%MN`S}HYb|iO<xAKRfxhOi{%f}rj<`*bQ"
    "uOhGP_=q-0R>QiFS&Zpc=Ecv){<>c}`v;@*{6F+Wpc("
)


@pytest.mark.parametrize(
    "poly_class, content",
    [(HornerMultivarPolynomial, HEURISTIC), (HornerMultivarPolynomialOpt, OPTIMAL)],
)
def test_load_with_factorisation_tree(poly_class, content, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    path = tmp_path / "poly.pickle"
    path.write_bytes(zlib.decompress(base64.b85decode(content)))
    loaded = load_pickle(str(path))
    assert type(loaded) is poly_class

    # NOTE: the search might find a different factorisation than the earlier version
    assert isinstance(loaded.factorisation_tree, FactorisedNode)

    # requires compiling the instructions from the loaded factorisation, since the cache is empty
    assert loaded(X) == loaded._eval_recipe(X, dtype=float) == -29.0
    representation = str(loaded)
    loaded.compute_string_representation()
    assert str(loaded) == representation
