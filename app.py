"""Customer Segmentation Engine — Streamlit dashboard.
Run: streamlit run app.py
"""
from __future__ import annotations
import io
import html
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title='Customer Segmentation Engine', page_icon='👥', layout='wide')
st.markdown('''<style>.block-container{padding-top:1.4rem}h1{color:#5030bd}div[data-testid="stMetric"]{background:#f5f3ff;padding:16px;border-radius:12px;border:1px solid #e9e5ff}</style>''',unsafe_allow_html=True)

@st.cache_data
def sample_data():
    rng=np.random.default_rng(42)
    rows=[]
    for i in range(1,501):
        segment=rng.choice(4,p=[.2,.35,.3,.15]); freq=int(rng.poisson([15,7,3,1][segment])+1)
        recency=int(rng.integers(*[(1,25),(15,90),(45,190),(150,365)][segment]))
        spend=float(rng.lognormal(np.log([130,85,55,40][segment]),.38))
        rows.append({'customer_id':f'C{i:05d}','recency':recency,'frequency':freq,'monetary':round(freq*spend,2),'region':rng.choice(['North','South','East','West'])})
    return pd.DataFrame(rows)

def read_data(upload):
    if upload is None:return sample_data()
    if upload.name.lower().endswith('.csv'):return pd.read_csv(upload)
    return pd.read_excel(upload)

def rfm_from_transactions(df,customer,date,order,amount):
    data=df[[customer,date,order,amount]].copy()
    data[date]=pd.to_datetime(data[date],errors='coerce',utc=True)
    data[amount]=pd.to_numeric(data[amount],errors='coerce')
    data=data.dropna(subset=[customer,date,order,amount]);data=data[data[amount]>=0]
    if data.empty:raise ValueError('No valid transactions remain after cleaning.')
    anchor=data[date].max()+pd.Timedelta(days=1)
    result=data.groupby(customer,dropna=True).agg(last_purchase=(date,'max'),frequency=(order,'nunique'),monetary=(amount,'sum')).reset_index()
    result['recency']=(anchor-result['last_purchase']).dt.days
    result=result.drop(columns=['last_purchase']).rename(columns={customer:'customer_id'})
    return result

def prepare(df,features):
    data=df.copy()
    for col in features:data[col]=pd.to_numeric(data[col],errors='coerce')
    data=data.dropna(subset=features).copy()
    if data.empty:raise ValueError('No valid rows remain for the selected features.')
    if len(data)<3:raise ValueError('At least three valid customers are needed.')
    if data[features].nunique().max()<2:raise ValueError('Selected features have no variation.')
    X=data[features].astype(float)
    if not np.isfinite(X.to_numpy()).all():raise ValueError('Features must contain finite numbers.')
    # RFM quantities are typically skewed; nonnegative features use log1p.
    for col in features:
        if (X[col]>=0).all():X[col]=np.log1p(X[col])
    scaled=StandardScaler().fit_transform(X)
    return data,scaled

def label_segments(data):
    if not {'recency','frequency','monetary'}.issubset(data.columns):
        sizes=data.groupby('cluster').size().sort_values(ascending=False)
        return {int(c):f'Segment {int(c)+1}' for c in sizes.index}
    profile=data.groupby('cluster')[['recency','frequency','monetary']].mean()
    # Relative score: lower recency is better, higher frequency/monetary better.
    desirability=(-profile['recency'].rank(pct=True)+profile['frequency'].rank(pct=True)+profile['monetary'].rank(pct=True))
    ranked=desirability.sort_values(ascending=False).index.tolist()
    labels=['Champions','Loyal','Potential','At Risk','Dormant']
    return {int(c):labels[i] if i<len(labels) else f'Segment {i+1}' for i,c in enumerate(ranked)}

def export_html(summary,metrics):
    rows=''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in summary.itertuples(index=False,name=None))
    heads=''.join(f'<th>{html.escape(str(c))}</th>' for c in summary.columns)
    return ('<!doctype html><html><head><meta charset="utf-8"><title>Segmentation Report</title>'
            '<style>body{font-family:Arial;max-width:1100px;margin:40px auto;color:#18233d}th,td{padding:12px;border-bottom:1px solid #ddd;text-align:left}th{background:#eae7ff}table{border-collapse:collapse;width:100%}</style></head><body>'
            '<h1>Customer Segmentation Report</h1>'+''.join(f'<p><b>{html.escape(k)}:</b> {html.escape(str(v))}</p>' for k,v in metrics.items())+f'<table><thead><tr>{heads}</tr></thead><tbody>{rows}</tbody></table></body></html>')

st.title('👥 Customer Segmentation Engine')
st.caption('RFM analytics · K-Means clustering · customer profiling · exportable insights')
with st.sidebar:
    st.header('Dataset & configuration')
    uploaded=st.file_uploader('Upload CSV or Excel',type=['csv','xlsx'])
    st.caption('No upload? A reproducible synthetic dataset is used.')
try:
    raw=read_data(uploaded)
    if raw.empty:raise ValueError('The uploaded dataset is empty.')
    with st.sidebar:
        mode=st.radio('Data format',['Customer features','Transactions'])
        if mode=='Transactions':
            customer=st.selectbox('Customer ID column',raw.columns,index=0)
            date=st.selectbox('Purchase date column',raw.columns,index=min(1,len(raw.columns)-1))
            order=st.selectbox('Order ID column',raw.columns,index=min(2,len(raw.columns)-1))
            amount=st.selectbox('Transaction amount column',raw.columns,index=min(3,len(raw.columns)-1))
            if len({customer,date,order,amount})<4:raise ValueError('Choose four different transaction columns.')
            data=rfm_from_transactions(raw,customer,date,order,amount)
        else:data=raw.copy()
        default=[x for x in ['recency','frequency','monetary'] if x in data.columns]
        candidates=[c for c in data.columns if pd.to_numeric(data[c],errors='coerce').notna().sum()>2]
        features=st.multiselect('Clustering features',candidates,default=default or candidates[:3])
        if not features:raise ValueError('Select at least one numeric clustering feature.')
        k=st.slider('Number of clusters',2,10,5)
        optimize=st.checkbox('Evaluate silhouette scores',value=True)
    clean,scaled=prepare(data,features)
    if len(clean)<=k:raise ValueError('More valid rows than clusters are required.')
    model=KMeans(n_clusters=k,random_state=42,n_init=10)
    clean['cluster']=model.fit_predict(scaled)
    names=label_segments(clean)
    clean['segment']=clean['cluster'].map(names)
    a,b,c,d=st.columns(4)
    a.metric('Customers',f'{len(clean):,}')
    b.metric('Segments',k)
    c.metric('Features',len(features))
    d.metric('Missing / excluded rows',len(data)-len(clean))
    tabs=st.tabs(['Overview','RFM Analysis','Clusters & PCA','Profiles','Model Quality','Export'])
    with tabs[0]:
        left,right=st.columns(2)
        counts=clean['segment'].value_counts().rename_axis('segment').reset_index(name='customers')
        with left:st.plotly_chart(px.pie(counts,names='segment',values='customers',hole=.5,title='Customer distribution'),use_container_width=True)
        with right:st.plotly_chart(px.bar(counts,x='segment',y='customers',color='segment',title='Segment sizes'),use_container_width=True)
        st.subheader('Dataset preview');st.dataframe(clean.head(50),use_container_width=True)
    with tabs[1]:
        if {'recency','frequency','monetary'}.issubset(clean.columns):
            x,y=st.columns(2)
            with x:st.plotly_chart(px.scatter(clean,x='recency',y='frequency',color='segment',hover_data=['monetary'],title='Recency vs frequency'),use_container_width=True)
            with y:st.plotly_chart(px.box(clean,x='segment',y='monetary',color='segment',title='Monetary distribution'),use_container_width=True)
            st.dataframe(clean.groupby('segment')[['recency','frequency','monetary']].mean().round(2),use_container_width=True)
        else:st.info('Select recency, frequency and monetary columns or use Transactions mode to enable RFM charts.')
    with tabs[2]:
        if scaled.shape[1]>=2:
            pca=PCA(n_components=2,random_state=42).fit(scaled)
            coords=pca.transform(scaled)
            plot=clean[['segment']].copy();plot['PC1']=coords[:,0];plot['PC2']=coords[:,1]
            st.plotly_chart(px.scatter(plot,x='PC1',y='PC2',color='segment',title=f'PCA projection (explained variance {sum(pca.explained_variance_ratio_):.1%})'),use_container_width=True)
            st.caption('PCA is used for visualization only; K-Means is trained on all selected scaled features.')
        else:st.info('Choose at least two features for a 2D PCA visualization.')
    with tabs[3]:
        profile=clean.groupby('segment')[features].mean().round(2)
        profile.insert(0,'customers',clean.groupby('segment').size())
        st.dataframe(profile,use_container_width=True)
        st.plotly_chart(px.bar(profile.reset_index(),x='segment',y=features[0],color='segment',title=f'Mean {features[0]} by segment'),use_container_width=True)
        st.subheader('Potential marketing actions')
        for name in profile.index:
            advice={'Champions':'Consider VIP recognition and referral benefits.','Loyal':'Offer personalized recommendations and retention benefits.','Potential':'Test onboarding, product education and relevant cross-sells.','At Risk':'Review disengagement and test opt-in re-engagement.','Dormant':'Consider a permission-based win-back campaign.'}.get(name,'Review this group’s characteristics before selecting a campaign.')
            st.write(f'**{name}:** {advice}')
        st.caption('Labels and suggestions are heuristics, not verified customer intent.')
    with tabs[4]:
        if optimize:
            max_k=min(10,len(clean)-1)
            scores=[]
            # Limit expensive evaluation for large datasets.
            sample=scaled if len(scaled)<=2500 else scaled[np.random.default_rng(42).choice(len(scaled),2500,replace=False)]
            for candidate in range(2,min(max_k,len(sample)-1)+1):
                labels=KMeans(n_clusters=candidate,random_state=42,n_init=10).fit_predict(sample)
                if len(set(labels))>1:scores.append({'k':candidate,'silhouette':silhouette_score(sample,labels,sample_size=min(1000,len(sample)),random_state=42)})
            if scores:
                st.plotly_chart(px.line(pd.DataFrame(scores),x='k',y='silhouette',markers=True,title='Silhouette score by number of clusters'),use_container_width=True)
                st.caption('Scores are descriptive and do not guarantee meaningful or actionable segments.')
        else:st.info('Enable silhouette evaluation in the sidebar.')
    with tabs[5]:
        summary=clean.groupby('segment')[features].mean().round(2).reset_index()
        summary.insert(1,'customers',summary['segment'].map(clean['segment'].value_counts()))
        st.download_button('Download customer assignments (CSV)',clean.to_csv(index=False).encode(),file_name='segmented_customers.csv',mime='text/csv')
        st.download_button('Download segment summary (CSV)',summary.to_csv(index=False).encode(),file_name='segment_summary.csv',mime='text/csv')
        st.download_button('Download HTML report',export_html(summary,{'Customers':len(clean),'Segments':k,'Features':', '.join(features)}).encode(),file_name='segmentation_report.html',mime='text/html')
        st.warning('Customer data can be sensitive. Review and secure exports before sharing.')
except Exception as exc:
    st.error(f'Unable to analyze dataset: {exc}')
    st.info('Try the built-in sample dataset, or upload a CSV with numeric columns. For transaction data provide customer ID, date, order ID and amount.')
