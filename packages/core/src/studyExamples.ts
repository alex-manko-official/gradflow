import type { ExampleInfo } from './examples';
import { defaultStudy, type Study } from './study';
import { studyWorkspace } from './studyBlocks';

// Small, generated practice sets. No real competition files are bundled.
function demo(slug:string,name:string,settings:Partial<Study> & Pick<Study,'target'|'id'>,features:string[],
    example:(i:number)=>[string, string|number, (number|string)[]], header=settings.target):ExampleInfo {
  const prefix=slug+'-';
  const s={...defaultStudy,...settings,train:prefix+'train.csv',test:prefix+'test.csv',sample:prefix+'sample.csv',result:'submission.csv'};
  const names=s.id ? [s.id,...features] : features;
  const train=[[...names,s.target].join(',')],test=[names.join(',')],sample=[(s.id || 'ImageId')+','+header];
  for(let i=0;i<60;i++){
    const [id,label,values]=example(i);
    const row=s.id ? [id,...values] : values;
    if(i<48)train.push([...row,label].join(','));
    else {test.push(row.join(','));sample.splice(1,0,(s.id ? id : i-47)+',0');}
  }
  return {id:slug,name,blurb:'Practice with synthetic data. Explore features in Data, run cross-validation and export a Kaggle submission.',
    workspace:()=>studyWorkspace(s),files:[{name:s.train,text:train.join('\n')},{name:s.test,text:test.join('\n')},{name:s.sample,text:sample.join('\n')}]};
}
export const CLUSTER_EXAMPLE:ExampleInfo={
  id:'customer-groups',name:'Customer groups · K-means clustering',
  blurb:'Group customers by orders and basket size. Each row has an ID and two features, with no known group.',
  files:[{name:'customers.csv',text:['customer_id,orders,average_basket',
    ...Array.from({length:36},(_,i)=>{
      const [orders,basket]=[[3,18],[5,90],[20,42]][i%3];
      return [1001+i,orders+i%5-2,basket+i*7%17-8].join(',');
    })].join('\n')}],
  workspace:()=>studyWorkspace({...defaultStudy,model:'K-means',target:'',train:'customers.csv',test:'',sample:'',
    id:'customer_id',result:'clusters.csv',predictionName:'cluster'}),
};

export const STUDY_EXAMPLES = [
  demo('titanic','Titanic · Passenger survival',{target:'Survived',id:'PassengerId',second:'Linear'},
    ['Pclass','Sex','Age','Fare','Embarked'],i=>[String(101+i),+(i%3===0 || i%5===1),
      [1+i%3,i%3 ? 'male':'female',i%7===0 ? '' : 9+(i*17)%64,10+i%9*12,i%2 ? 'C':'S']]),
  demo('house-prices','House Prices · Regression',{target:'SalePrice',id:'Id',metric:'RMSLE',output:'Values',split:'K-fold'},
    ['Area','Neighborhood','YearBuilt'],i=>[String(400+i),85000+i%17*9500+i%3*3000,[650+i%17*110,['East','Hill','West'][i%3],1980+i%32]]),
  demo('spaceship','Spaceship Titanic · Groups',{target:'Transported',id:'PassengerId',split:'Group',key:'Group'},
    ['Group','HomePlanet','CryoSleep','Age'],i=>[String(1000+Math.floor(i/3))+'_0'+(1+i%3),i%4<2 ? 'True':'False',
      [Math.floor(i/3),i%2 ? 'Mars':'Earth',i%4<2 ? 'True':'False',11+i%45]]),
  demo('digit-submission','Digit Recognizer · Pixel columns',{target:'label',id:'',model:'Linear'},
    Array.from({length:64},(_,i)=>'pixel'+i),i=>['',i%3,Array.from({length:64},(_,p)=>{
      const x=p%8,y=Math.floor(p/8);
      const ink = i%3===0 ? (x===1||x===6||y===0||y===7) : i%3===1 ? x===4 : (y===0||y===4||y===7||(y<4 ? x===6 : x===1));
      return ink ? 235+i%20 : i%12;
    })],'Label'),
  demo('photo-submission','Image labels · Class probabilities',{target:'label',id:'filename',model:'Dense',metric:'Log loss',output:'Probability'},
    ['red','green','blue','texture'],i=>['frame-'+i+'.png',i%2 ? 'leaf':'flower',[i%2?70:210,i%2?185:80,40+i%37,i%5]],'leaf'),
];
