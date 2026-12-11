"""Evidencia del proyecto. No modifica el cálculo de StefanLab."""
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent / 'evidencia'
VIDEOS = {1:'1HqCMzQWl2sC_htBDvSbah4eSC2prFo1d',2:'15H32CuQam2BN1U92ZEnGgxSLH3b818ke',3:'1YPPWl3HuVjx-Z3Th7RSN8n9e5syftlar'}
OBS = {1:[('3–10','Gota redondeada'),('20–40','Cambios ópticos internos y opacidad'),('50–55','Formación de punta'),('60–67','Geometría final registrada')],2:[('0–10','Gota redondeada'),('20–60','Aumento de opacidad'),('60–80','Modificación progresiva del ápice'),('80–89','Geometría final registrada')],3:[('11,70–12,00','Primera extensión rápida'),('38–39','Segundo evento de extensión rápida')]}

def mostrar_resultados():
    st.subheader('Evidencia experimental y resultados numéricos')
    st.caption('Física Experimental de Termodinámica · Universidad de Panamá')
    if not BASE.is_dir():
        st.warning('Falta cargar la carpeta evidencia junto a resultados.py.')
        return
    exp,num=st.tabs(['Ensayos experimentales','Escenarios numéricos'])
    with exp:
        st.info('Baño hielo–sal: −11,6 a −11,5 °C (incertidumbre instrumental adoptada ±0,1 °C). Temperatura de la placa sin asignación confiable por ensayo. Diámetro final medido de las gotas 1 y 2: (5,0 ± 0,5) mm, según lectura de regla milimetrada.')
        st.dataframe(pd.DataFrame({'Ensayo':[1,2,3],'Fenómeno':['Solidificación','Solidificación','Extensión rápida'],'Duración del video (s)':[67.77,89.74,53.89],'FPS del archivo':[30,119.96,59.97]}),hide_index=True)
        st.caption('Registros filtrados por calidad visual e independencia. Duración del video no equivale al tiempo de solidificación.')
        n=st.selectbox('Seleccionar ensayo',[1,2,3],format_func=lambda i:f'Ensayo {i} — '+('Extensión rápida' if i==3 else 'Solidificación'),key='evidencia_ensayo')
        st.markdown(f'[Abrir video en Drive](https://drive.google.com/file/d/{VIDEOS[n]}/view)')
        if st.checkbox('Mostrar video de Drive',key='evidencia_video'):
            components.iframe(f'https://drive.google.com/file/d/{VIDEOS[n]}/preview',height=400)
        st.image(str(BASE/f'ensayo_{n}.jpg'),caption=f'Ensayo {n}. Fotogramas extraídos del registro, tiempos del archivo.')
        st.dataframe(pd.DataFrame(OBS[n],columns=['Intervalo (s)','Observación']),hide_index=True)
        if n in (1,2):
            st.image(str(BASE/'geometria.png'),caption='Ascenso aparente del ápice normalizado por el ancho inicial aparente.')
            st.warning('Lecturas manuales preliminares, sin incertidumbre espacial validada. No representan el frente sólido–líquido ni el aumento de volumen. No introducirlas como frente_mm en Comparación.')
            st.download_button('Descargar mediciones geométricas', (BASE/'geometria.csv').read_bytes(),'geometria.csv','text/csv',key='evidencia_csv')
        else:
            st.write('La extensión rápida puede estar asociada al mojado o a la interacción con una capa superficial fría. No se confirma una ruptura por presión interna.')
    with num:
        st.info('Escenarios paramétricos: H = 1, 1,5 y 2 mm; placa supuesta a −10 °C; agua inicial a 23 °C; cara superior adiabática. No son mediciones experimentales ni un ajuste a los videos.')
        df=pd.read_csv(BASE/'resumen_numerico.csv')
        st.dataframe(df[['escenario','H_mm','t99_s','celda_mm','residuo_relativo_max']],hide_index=True)
        x=df.H2_mm2.to_numpy(); y=df.t99_s.to_numpy(); a,b=np.polyfit(x,y,1); r2=1-np.sum((y-(a*x+b))**2)/np.sum((y-y.mean())**2)
        st.latex(r't_{99}='+f'{a:.3f}H^2+{b:.3f}'+r'\qquad R^2='+f'{r2:.5f}')
        st.caption('H en mm; t99 en s. Ajuste de tres escenarios del mismo modelo, no validación independiente.')
        for name,caption in [('01_espesor_vs_tiempo.png','Espesor equivalente de hielo'),('02_ajuste_altura_cuadrada.png','Ajuste del tiempo al 99 %'),('03_fraccion_solida.png','Fracción sólida media'),('04_mapa_termico_H2mm.png','Mapa térmico, H = 2 mm'),('05_perfiles_temperatura.png','Perfiles espaciales de temperatura'),('06_perfiles_fraccion_solida.png','Perfiles de fracción sólida')]:
            st.image(str(BASE/name),caption=caption)
        st.write('Refinamiento de malla en el escenario 01: 60 y 120 celdas; diferencia máxima 0,0078 mm, media 0,0007 mm. No constituye incertidumbre experimental.')
        st.download_button('Descargar resumen numérico CSV',(BASE/'resumen_numerico.csv').read_bytes(),'resumen_numerico.csv','text/csv',key='evidencia_num_csv')
        for i in range(1,4):
            f=f'Escenario_0{i}.zip'; st.download_button(f'Descargar escenario 0{i}',(BASE/f).read_bytes(),f,'application/zip',key=f'evidencia_zip_{i}')
        st.caption('El modelo 1D no reproduce expansión, punta, mojado ni escarcha. La comparación directa del frente experimental queda pendiente de una identificación y calibración confiables.')
