# learn_L vs learn_A (world 0; 8 paired objectives; code cc594b874 / cc594b874)

| measure | learn_L | learn_A | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.750 | 0.375 | +0.375 [+0.125, +0.750], p 0.250 |
| discounted verified return | 0.376 | 0.321 | +0.055 [-0.035, +0.134], p 0.281 |
| final acceptance share | 0.875 | 0.562 | +0.312 [+0.125, +0.500], p 0.062 |
| chosen action is a progress action (all) | 0.297 | 0.242 | +0.055 [-0.003, +0.103], p 0.102 |
| ... ordinary decisions only | 0.245 | 0.242 | +0.003 [-0.122, +0.135], p 0.969 |
| incompatible installs | 2.125 | 3.000 | -0.875 [-2.375, +0.625], p 0.438 |
| dependency failures | 1.875 | 0.250 | +1.625 [+0.375, +2.625], p 0.062 |
| no-op repeats | 1.375 | 0.375 | +1.000 [+0.000, +2.125], p 0.250 |
| inspect actions | 3.375 | 6.375 | -3.000 [-4.875, -1.000], p 0.047 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.337 / 0.341 | 3 / 2 | 0.133 / 0.250 | alpha 0.567 |
| 4-7 | 0.415 / 0.301 | 3 / 1 | 0.358 / 0.234 | alpha 2.478 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | user login | 1, 0.41, inspect:auth service=info inspect:database=info inspect:search index=info install:database/sqlite=dependency inspect:tls certificate=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/sqlite=incompatible install:database/postgres=inco | 1, 0.58, inspect:auth service=info inspect:database=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/postgres=incompatible install:database/mysql=installed install:auth service/jwt=incompatible install:auth service/oauth=incompatible install |
| 1 | full-text search | 1, 0.48, inspect:auth service=info install:tls certificate/letsencrypt=incompatible inspect:search index=info install:search index/elasticsearch=installed install:search index/meilisearch=noop inspect:message queue=info inspect:web server=info install:search index/opensearch=noop install:search index/meilise | 1, 0.59, inspect:search index=info install:search index/elasticsearch=installed inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info install:web server/nginx=dependency install:tls certificate/letsencrypt=incompatible install:tls certifica |
| 2 | file uploads | 0, 0.13, install:database/mysql=dependency inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:web server=info inspect:cache=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop install:database/mysql=installed install:cache/in-memo | 0, 0.00, inspect:object storage=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:auth service=info inspect:search index=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible install:tls certificate/self- |
| 3 | background jobs | 1, 0.33, install:database/mysql=dependency inspect:message queue=info install:search index/elasticsearch=installed inspect:auth service=info inspect:cache=info inspect:database=info install:object storage/minio=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install: | 0, 0.19, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:web server=info inspect:search index=info inspect:object storage=info install:search index/elasticsearch=installed install:message queue/rabbitmq=installed install:tls c |
| 4 | user login | 1, 0.70, inspect:auth service=info inspect:database=info install:tls certificate/self-signed=installed install:object storage/s3=dependency install:database/mysql=installed install:auth service/ldap=installed | 1, 0.60, inspect:auth service=info inspect:database=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/postgres=incompatible install:database/mysql=installed install:auth service/oauth=incompatible install:auth service/ldap=installed |
| 5 | full-text search | 1, 0.44, install:auth service/ldap=dependency install:auth service/ldap=dependency inspect:database=info install:tls certificate/self-signed=installed install:database/mysql=installed install:search index/elasticsearch=installed install:search index/elasticsearch=noop install:tls certificate/self-signed=noop | 0, 0.41, inspect:search index=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed inspect:database=info inspect:database=info install:search index/opensearch=noop install:search index/elasticsearch=noop inspect:cache=info inspect:cache=info inspect:search index=inf |
| 6 | file uploads | 0, 0.14, inspect:web server=info inspect:tls certificate=info install:cache/redis=dependency install:tls certificate/self-signed=installed install:cache/redis=dependency install:cache/redis=dependency install:database/mysql=installed install:search index/elasticsearch=installed install:cache/redis=incompatib | 0, 0.00, inspect:object storage=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
| 7 | background jobs | 1, 0.38, install:database/mysql=dependency install:database/postgres=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:message queue/rabbitmq=dependency install:search index/elasticsearch=installed install:message queue/rabbitmq=installed inspect:database=info  | 0, 0.19, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:search index/elasticsearch=installed install:message queue/rabbitmq=installed install:tls c |
