"""Ejecutar: python -m streamlit run app.py"""
from dataclasses import asdict, replace
from pathlib import Path
from io import BytesIO
import json, zipfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from modelo import Parametros, simular, referencia, tabla, leer_experimento, comparar
from resultados import mostrar_resultados
st.set_page_config(page_title='StefanLab · Gotas', page_icon='❄️', layout='wide')
st.markdown('''<style>
.stApp {background:#f5f8fc;} h1,h2,h3 {color:#102e4a;}
[data-testid="stMetric"] {background:white;border:1px solid #dce5ef;border-radius:12px;padding:15px;}
.block-container {padding-top:6rem;} .eyebrow {color:#008b93;font-weight:700;letter-spacing:3px;font-size:12px;}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="eyebrow">TERMODINÁMICA EXPERIMENTAL · UNIVERSIDAD DE PANAMÁ</div>',unsafe_allow_html=True)
st.title('StefanLab — Congelación de gotas')
st.caption('Modelo térmico 1D · Evidencia experimental · Comparación reproducible')

@st.cache_data(show_spinner=False)
def calcular(p): return simular(p)

with st.sidebar:
    st.header('Configurar ensayo')
    st.caption('Valores iniciales ilustrativos: no son mediciones de sus gotas.')
    with st.form('controles'):
        nombre=st.text_input('Identificador del ensayo','Escenario ilustrativo')
        altura=st.number_input('Altura inicial / dominio (mm)',.2,20.,3.,.1)
        placa=st.number_input('Temperatura constante de la placa (°C)',-50.,-.1,-10.,.5)
        inicial=st.number_input('Temperatura inicial del agua (°C)',0.,50.,10.,1.)
        ambiente=st.number_input('Temperatura ambiente (°C)',-30.,50.,23.,1.)
        h=st.number_input('Coeficiente convectivo superior (W/m²·K)',0.,100.,0.,1.,help='0 = superficie superior aislada. Un valor supuesto requiere análisis de sensibilidad; no es una medición.')
        duracion=st.number_input('Duración de simulación (s)',10.,3600.,180.,10.)
        celdas=st.select_slider('Celdas del modelo',options=[30,60,120],value=60)
        with st.expander('Propiedades efectivas constantes'):
            rho=st.number_input('Densidad común (kg/m³)',500.,1500.,1000.,1.)
            ks=st.number_input('Conductividad del hielo (W/m·K)',.1,10.,2.22,.01)
            kl=st.number_input('Conductividad del agua (W/m·K)',.1,5.,.58,.01)
            cps=st.number_input('Calor específico del hielo (J/kg·K)',100.,10000.,2100.,10.)
            cpl=st.number_input('Calor específico del agua (J/kg·K)',100.,10000.,4180.,10.)
            latent=st.number_input('Calor latente (J/kg)',100000.,500000.,334000.,1000.)
        ejecutar=st.form_submit_button('Calcular escenario',type='primary',width="stretch")
    st.info('La temperatura de la mezcla de hielo y sal no sustituye automáticamente la temperatura de la placa.')

if ejecutar or 'resultado' not in st.session_state:
    p=Parametros(altura,placa,inicial,ambiente,h,duracion,celdas,rho,cps,cpl,ks,kl,latent)
    try:
        with st.spinner('Resolviendo conducción y cambio de fase…'):
            result=calcular(p)
        st.session_state.update(resultado=result,p=p,nombre=nombre)
    except (ValueError,RuntimeError) as e:
        st.error(str(e)); st.stop()
p=st.session_state.p; r=st.session_state.resultado
st.subheader(st.session_state.nombre)
st.caption(f'Escenario calculado: altura {p.altura_mm:g} mm · placa {p.placa_c:g} °C · agua {p.inicial_c:g} °C · {p.celdas} celdas. Pulse Calcular después de cambiar controles.')
a,b,c=st.columns(3)
a.metric('Solidificación al final',f'{100*(1-r["f"][:,-1].mean()):.1f} %')
idx=np.flatnonzero(1-r['f'].mean(axis=0)>=.99)
b.metric('Tiempo al 99 %',f'{r["t"][idx[0]]:.1f} s' if len(idx) else 'No alcanzado')
c.metric('Tamaño de celda',f'{p.altura_mm/p.celdas:.3f} mm')
st.caption('El 99 % es un criterio numérico de fracción sólida media; no prueba congelación completa experimental.')


def layout(fig,x,y):
    fig.update_layout(template='plotly_white',xaxis_title=x,yaxis_title=y,legend=dict(orientation='h'),margin=dict(t=35,b=35),height=390)
    return fig


def png_curva(r,comparison=None,source_label="Datos cargados"):
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    ax.plot(r['t'],r['s_mm'],color='#008b93',label='Modelo: espesor equivalente')
    if comparison is not None:
        ax.errorbar(comparison.tiempo_modelo_s,comparison.frente_mm,
                    yerr=comparison.get('incertidumbre_mm'),fmt='o',ms=4,color='#dd7137',label=source_label)
    ax.set(xlabel='Tiempo del modelo (s)',ylabel='Espesor / frente (mm)')
    ax.grid(alpha=.2); ax.legend()
    buf=BytesIO();fig.savefig(buf,format='png',dpi=300);plt.close(fig)
    return buf.getvalue()

sim,comp,obs,phys,export=st.tabs(['01 · Simulación','02 · Comparación','03 · Fotos y videos','04 · Física y alcance','05 · Exportar'])
with sim:
    st.write('Conducción vertical desde una placa fría. El dominio es una columna plana de área constante, no una gota tridimensional.')
    col1,col2=st.columns(2)
    with col1:
        fig=go.Figure(go.Scatter(x=r['t'],y=r['s_mm'],name='Modelo numérico',line=dict(color='#008b93',width=3)))
        show=st.checkbox('Mostrar referencia ideal de Neumann',value=False)
        if show:
            sr,tf,lam=referencia(p,r['t'])
            fig.add_trace(go.Scatter(x=r['t'],y=sr,name='Neumann: agua inicial a 0 °C',line=dict(dash='dash',color='#e6993e')))
            st.caption(f'Referencia semiinfinita monofásica: λ={lam:.4f}; alcanza la altura en {tf:.1f} s. Su comparación solo verifica el modelo cuando el agua comienza a 0 °C y el techo está aislado, antes del final.')
        st.plotly_chart(layout(fig,'Tiempo (s)','Espesor equivalente de hielo (mm)'),width="stretch")
    with col2:
        fig=go.Figure(go.Heatmap(x=r['t'],y=r['z_mm'],z=r['T'],colorscale='RdBu_r',colorbar=dict(title='°C')))
        st.plotly_chart(layout(fig,'Tiempo (s)','Altura sobre la placa (mm)'),width="stretch")
    frame=st.slider('Explorar un instante del cálculo',0,len(r['t'])-1,90,format='%d')
    st.write(f'**Instante seleccionado: {r["t"][frame]:.2f} s**')
    a,b=st.columns(2)
    with a:
        fig=go.Figure(go.Scatter(x=r['T'][:,frame],y=r['z_mm'],mode='lines',line=dict(color='#008b93',width=3)))
        st.plotly_chart(layout(fig,'Temperatura (°C)','Altura sobre la placa (mm)'),width="stretch")
    with b:
        fig=go.Figure(go.Heatmap(x=[0,1],y=r['z_mm'],z=np.tile((1-r['f'][:,frame])[:,None],(1,2)),zmin=0,zmax=1,colorscale=[[0,'#f4b675'],[1,'#1a94bb']],colorbar=dict(title='Fracción sólida')))
        fig=layout(fig,'Columna esquemática, sin escala horizontal','Altura (mm)')
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(fig,width="stretch")
    st.caption('Espesor equivalente = integral de la fracción sólida. Aproxima un frente plano bien definido; no representa la altura exterior de la gota ni la forma de la punta.')
    with st.expander('Sensibilidad a la temperatura de la placa'):
        delta=st.number_input('Variación de temperatura (°C)',.1,10.,2.,.1)
        if st.button('Comparar tres temperaturas'):
            f=go.Figure()
            with st.spinner('Calculando sensibilidad…'):
                for tp in [p.placa_c-delta,p.placa_c,p.placa_c+delta]:
                    if tp>=0: continue
                    rr=calcular(replace(p,placa_c=tp))
                    f.add_trace(go.Scatter(x=rr['t'],y=rr['s_mm'],name=f'{tp:g} °C'))
            st.plotly_chart(layout(f,'Tiempo (s)','Espesor equivalente (mm)'),width="stretch")
            st.caption('Estos son escenarios, no intervalos estadísticos de confianza.')
    with st.expander('Comprobación de malla y balance energético'):
        scale=max(abs(r['energia_extraida']).max(),1)
        st.write(f'Residuo relativo máximo del balance: {abs(r["residuo_energia"]).max()/scale:.2e}.')
        st.caption('El balance comprueba conservación discreta, no valida por sí solo la física ni la precisión espacial.')
        if st.button('Comparar malla actual con el doble de celdas'):
            with st.spinner('Refinando la malla…'):
                fine=calcular(replace(p,celdas=2*p.celdas))
            diff=abs(fine['s_mm']-r['s_mm'])
            st.write(f'Diferencia máxima: {diff.max():.4f} mm; media: {diff.mean():.4f} mm.')
            f=go.Figure()
            for rr,label in [(r,f'{p.celdas} celdas'),(fine,f'{2*p.celdas} celdas')]:
                f.add_trace(go.Scatter(x=rr['t'],y=rr['s_mm'],name=label))
            st.plotly_chart(layout(f,'Tiempo (s)','Espesor equivalente (mm)'),width="stretch")

comparison=None; metrics=None
with comp:
    st.subheader('Contrastar un ensayo con el modelo')
    st.write('CSV con columnas tiempo_s, frente_mm y, opcionalmente, incertidumbre_mm. Un ensayo por archivo; punto decimal y coma como separador. La incertidumbre debe corresponder a su procedimiento de medición.')
    st.download_button('Descargar plantilla vacía','tiempo_s,frente_mm,incertidumbre_mm\n','plantilla_experimento.csv','text/csv')
    file=st.file_uploader('Cargar mediciones del frente',type=['csv'])
    demo=st.checkbox('Usar ejemplo SINTÉTICO para aprender la interfaz',value=False)
    origin=st.number_input('Tiempo del video que corresponde a t = 0 del modelo (s)',min_value=0.,value=0.,step=.1)
    st.caption('Numérico: t = 0 es el inicio de enfriamiento del agua uniforme sobre la placa fría. No cambie este origen para forzar coincidencia. Si el video empieza después, hace falta otro estado inicial; no basta desplazar la curva.')
    compatible=st.checkbox('Confirmo que medí el frente desde la placa y que la aproximación plana es razonable',value=False)
    if file is not None or demo:
        try:
            if file is not None:
                df=leer_experimento(file,p.altura_mm)
                label='Datos experimentales cargados'
            else:
                sample=np.arange(10,len(r['t'])-1,30)
                df=pd.DataFrame({'tiempo_s':r['t'][sample], 'frente_mm':r['s_mm'][sample], 'incertidumbre_mm':np.full(len(sample),.05)})
                label='SINTÉTICO: generado por el mismo modelo'
                st.warning('Ejemplo sintético sin ruido: sirve para probar la interfaz. NO es evidencia experimental ni validación.')
            comparison,metrics=comparar(df,r,origin)
            fig=go.Figure(go.Scatter(x=r['t'],y=r['s_mm'],name='Modelo',line=dict(color='#008b93')))
            fig.add_trace(go.Scatter(x=comparison.tiempo_modelo_s,y=comparison.frente_mm,error_y=dict(type='data',array=comparison.get('incertidumbre_mm')),mode='markers',name=label,marker=dict(color='#dc7136')))
            st.plotly_chart(layout(fig,'Tiempo del modelo (s)','Frente / espesor equivalente (mm)'),width="stretch")
            if metrics['n']<2:
                st.warning('Menos de dos puntos dentro del intervalo simulado: amplíe la duración o revise el origen temporal.')
            elif compatible or demo:
                a,b,c=st.columns(3)
                a.metric('RMSE',f'{metrics["rmse_mm"]:.4f} mm');b.metric('MAE',f'{metrics["mae_mm"]:.4f} mm');c.metric('Sesgo (dato − modelo)',f'{metrics["sesgo_mm"]:.4f} mm')
                f=go.Figure(go.Scatter(x=comparison.tiempo_modelo_s,y=comparison.residuo_mm,mode='markers'))
                f.add_hline(y=0,line_dash='dash')
                st.plotly_chart(layout(f,'Tiempo del modelo (s)','Residuo (mm)'),width="stretch")
            else:
                st.info('Confirme la magnitud medida antes de interpretar métricas como comparación física.')
            st.caption(f'{metrics["n"]} puntos comparables; {metrics["excluidos"]} fuera del intervalo, excluidos sin extrapolar. No se ajusta ningún parámetro automáticamente.')
            st.dataframe(comparison,hide_index=True)
            st.download_button('Descargar comparación CSV',comparison.to_csv(index=False).encode('utf-8'),'comparacion_SINTETICA.csv' if demo and file is None else 'comparacion.csv','text/csv')
        except (ValueError,TypeError,pd.errors.ParserError) as e:
            comparison=None;metrics=None;st.error(f'No se pudo comparar: {e}')

with obs:
    mostrar_resultados()
    st.divider()
    st.subheader('Registro visual del ensayo')
    st.write('Cargue fotografías o un video original. Este visor no mide automáticamente ni identifica mecanismos físicos.')
    media=st.file_uploader('Fotos o video local',type=['png','jpg','jpeg','mp4','webm'],accept_multiple_files=True)
    if media:
        for item in media:
            st.caption(item.name)
            if item.name.lower().endswith(('.mp4','.webm')): st.video(item)
            else: st.image(item, width=650)
    notes=st.text_area('Observaciones: instante, cambio visible y dudas',key='notas',height=140,placeholder='Ej.: G01, t_video = … s, aparece una punta. No se identifican fragmentos en esta imagen.')
    st.download_button('Guardar notas',notes.encode('utf-8'),'observaciones.txt','text/plain')
    st.info('Para medir en Tracker: calibrar con una escala del mismo plano, confirmar velocidad de grabación y distinguir frente de congelación de contorno exterior. Los videos no se incluyen automáticamente en el paquete de resultados.')

with phys:
    st.subheader('Qué representa este modelo')
    st.markdown('''La aplicación resuelve una columna de agua de altura fija, inicialmente uniforme, con temperatura impuesta en la base y convección opcional en la cara superior. Se emplea un método de volúmenes finitos conservativo en **entalpía**, con integración temporal BDF. La energía latente se representa explícitamente, sin imponer márgenes artificiales de 5 mm.

Se supone agua pura con cambio de fase a 0 °C, propiedades constantes y densidad común. Se omiten expansión, curvatura, convección interna, pérdidas laterales, resistencia de contacto, nucleación y subenfriamiento. La temperatura de la placa es una entrada: no se simula la placa ni el baño de hielo y sal.''')
    st.latex(r'\rho\frac{\partial h}{\partial t}=\frac{\partial}{\partial z}\left(k\frac{\partial T}{\partial z}\right)')
    st.latex(r'h=\begin{cases}c_sT & T<0\\ f_l L_f & T=0\\ L_f+c_lT & T>0\end{cases}')
    st.latex(r's_{eq}(t)=\int_0^H (1-f_l)\,dz')
    st.write('En las celdas parcialmente solidificadas, T = 0 °C y la conductividad se interpola linealmente entre fases; las caras usan media armónica. El tamaño de celda limita la resolución del frente.')
    with st.expander('Referencia analítica de Neumann'):
        st.latex(r's(t)=2\lambda\sqrt{\alpha_s t},\quad\lambda e^{\lambda^2}\operatorname{erf}(\lambda)=\frac{c_s(0-T_p)}{L_f\sqrt{\pi}}')
        st.write('Agua inicialmente a 0 °C y dominio semiinfinito. Se muestra solo hasta alcanzar H; no modela el enfriamiento posterior. Se usa como referencia matemática, no como descripción completa de la gota.')
    with st.expander('Punta de hielo'):
        st.write('La literatura relaciona la punta con la expansión al solidificarse y la geometría del frente. Esta aplicación no calcula la forma exterior: la punta se estudia mediante los videos y bibliografía, no mediante la columna coloreada.')
        st.markdown('[Marín et al., 2014 · DOI 10.1103/PhysRevLett.113.054301](https://doi.org/10.1103/PhysRevLett.113.054301)')
    with st.expander('Ruptura o “explosión”'):
        st.write('La fractura por presión está documentada cuando una envoltura de hielo confina líquido. No se puede atribuir ese mecanismo a un video sin comprobar el confinamiento y la expulsión de material. Este modelo no predice presión, grietas ni fragmentos.')
        st.markdown('[Wildeman et al., 2017 · DOI 10.1103/PhysRevLett.118.084101](https://doi.org/10.1103/PhysRevLett.118.084101)')
    with st.expander('Humedad o “sudado” de la placa'):
        st.write('Registrar aparición y evolución de humedad, escarcha o líquido. Distinguir condensación, fusión de escarcha y agua procedente del montaje requiere temperaturas y observación. El modelo no calcula humedad del aire ni flujos de masa.')
    st.markdown('[Referencia sobre el problema de Stefan y verificación analítica: Salvatori y Tosi, 2009](https://doi.org/10.3390/a2031177)')
    st.warning('Versión de investigación inicial. La verificación numérica no equivale a validación experimental. Las propiedades son valores aproximados de trabajo, que deben documentarse para el artículo. No presentar parámetros ilustrativos como mediciones.')

with export:
    st.subheader('Resultados para el artículo')
    st.download_button('Curva del modelo · PNG 300 dpi',png_curva(r),'curva_modelo.png','image/png')
    manifest={'aplicacion':'StefanLab 1.0','ensayo':st.session_state.nombre,'parametros':asdict(p),
        'modelo':'volumenes_finitos_entalpia_1D_BDF','datos':'SINTETICOS' if demo and file is None else ('CSV cargado' if file else 'sin datos experimentales'),
        'origen_video_s':origin,'comparacion_confirmada':compatible,'metricas':metrics,
        'supuestos':['densidad comun','area constante','sin expansion','placa constante','sin perdidas laterales','sin nucleacion'],
        'notas':st.session_state.get('notas','')}
    bundle=BytesIO()
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('parametros_y_alcance.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        zf.writestr('modelo.csv',tabla(r).to_csv(index=False))
        zf.writestr('curva_modelo.png',png_curva(r))
        profiles=pd.DataFrame({'tiempo_s':np.repeat(r['t'],len(r['z_mm'])),'altura_mm':np.tile(r['z_mm'],len(r['t'])),'temperatura_C':r['T'].T.ravel(),'fraccion_liquida':r['f'].T.ravel()})
        zf.writestr('campos_termicos.csv',profiles.to_csv(index=False))
        if comparison is not None:
            zf.writestr('comparacion.csv',comparison.to_csv(index=False))
            zf.writestr('comparacion.png',png_curva(r,comparison,label))
            if file is not None: zf.writestr('datos_originales.csv',file.getvalue())
    st.download_button('Descargar paquete del escenario · ZIP',bundle.getvalue(),'resultados_StefanLab.zip','application/zip',type='primary')
    st.caption('Incluye parámetros, supuestos, campos térmicos, curva y, cuando se cargan datos, comparación. Descargue el paquete antes de cerrar; la aplicación no conserva automáticamente archivos ni notas.')
