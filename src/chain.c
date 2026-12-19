#include <stdlib.h>
void order(int n,int m,int *offset,int *word,double *weight,int *doc,int *out){
 int *start=calloc(m+1,sizeof(int)), *pos=calloc(m,sizeof(int)), *ix=calloc(offset[n],sizeof(int)),*used=calloc(n,sizeof(int));
 double *val=calloc(offset[n],sizeof(double)), *score=calloc(n,sizeof(double));
 for(int k=0;k<offset[n];k++)start[word[k]+1]++;
 for(int i=1;i<=m;i++)start[i]+=start[i-1];
 for(int i=0;i<n;i++)for(int k=offset[i];k<offset[i+1];k++){int j=word[k],p=start[j]+pos[j]++;ix[p]=i;val[p]=weight[k];}
 int cur=0;
 for(int t=0;t<n;t++){
  out[t]=cur;used[cur]=1;
  for(int k=offset[cur];k<offset[cur+1];k++)for(int p=start[word[k]];p<start[word[k]+1];p++)score[ix[p]]+=weight[k]*val[p];
  double best=-1;int next=-1;
  for(int j=0;j<n;j++){double s=score[j]+(doc[cur]!=doc[j]?.05:0);score[j]=0;if(!used[j]&&s>best){best=s;next=j;}}
  cur=next;
 }
 free(start);free(pos);free(ix);free(used);free(val);free(score);
}
