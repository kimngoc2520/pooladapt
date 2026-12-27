/** Informational only: Run Query owns initialization, switching and inference. */
export function CorpusLifecycle({authorized=false,dataset='scifact',pending=false}:{authorized?:boolean;dataset?:string;pending?:boolean}){
  return <div className="notice" role="status">{!authorized?
    'Cloud initialization is disabled pending owner compute authorization.':pending?
    `Request in flight for ${dataset}: the same resource owner checks or initializes the corpus, runs admission checks, then executes inference. Waiting for the recorded result; no automatic retry.`:
    'Run Query initializes the selected Dataset when needed, including after scale-to-zero. One corpus is resident at a time. Initialization and inference share one request and resource owner. Navigation does not activate GPU.'}</div>;
}
