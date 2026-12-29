import { GradflowError } from './ir';

export const dimensionModes = {
  value:'value', add:'+', subtract:'−', multiply:'×', divide:'÷',
  floor:'floor division', remainder:'remainder', min:'minimum', max:'maximum', round:'round'
};
export type DimensionMode = keyof typeof dimensionModes;
export function calculateSize(mode: string, a:number, b:number, blockId?:string){
  if((mode==='divide'||mode==='floor'||mode==='remainder')&&b===0)
    throw new GradflowError('Use a nonzero divisor for a size.',{blockId});
  let value:number;
  switch(mode){
    case 'value':value=a;break;
    case 'add':value=a+b;break;
    case 'subtract':value=a-b;break;
    case 'multiply':value=a*b;break;
    case 'divide':value=a/b;break;
    case 'floor':value=Math.floor(a/b);break;
    case 'remainder':value=a%b;break;
    case 'min':value=Math.min(a,b);break;
    case 'max':value=Math.max(a,b);break;
    case 'round':value=Math.round(a);break;
    default:throw new GradflowError('Choose a size operation.',{blockId});
  }
  if(!Number.isFinite(value)||Math.abs(value)>Number.MAX_SAFE_INTEGER)
    throw new GradflowError('Size is outside the supported numeric range.',{blockId});
  return value;
}
