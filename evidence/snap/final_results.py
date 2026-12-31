"""Second revision with every earlier competitor, grade and deadline."""
from .results import primary,STAGES
from .records import commit_once,path,pack

if __name__=='__main__':
    z,i=primary(STAGES+('project',),'project.protected')
    commit_once(path('final_scores'),pack(z))
    commit_once(path('final_contrasts'),pack(i))
    print(z['grades'],z['failed'],len(i),z['radius'])
