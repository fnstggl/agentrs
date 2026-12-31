# When can a backup be identified?

## Constructive checks

The openings determine the offset. All pairs below subtract it. With first root 0, first page identity, final root 2 and every final column advancing by one modulo four, the root controls give (2,3), Alias gives (3,0), and both walks give (1,2). The offsets distinguish Keep from Code.

Two more orders always separate Stay from Return. For i = 0 then 3, take both roots zero. All references advance by one modulo four except these self links.

* Page one has field i at record 1 and field i+1 at record 2.
* Page two has field i+2 at record 3.

Stay always advances, giving (2,3). Return advances once at the start of each page. Later it stalls exactly when the previous step advanced and the primary identifies a self link. After a stall both a rejected self reference and an accepted ordinary one advance, since no two fields share the self link. The code reduces the remaining eight primaries to four symbols, the three special fields and all others. Among all 65,536 patterns just 576 mimic (2,3). Every mimic has its second primary outside this triple. The two excluded triples cover every field. This sufficient design uses 265 moves including openings and control separation. It makes no minimality claim.

The first ordered pair itself can be read in four extra orders. Set the first page to identity. Treat records 0 and 1 as launch points, 2 and 3 as absorbing. At each launch a field encodes one bit of its number by pointing to 2 or 3. Two orders read the primary. Repeat with that primary self-referencing at both launch records to read the backup. No later action changes the result.

For a necessary history witness use permutation fields (2,1,0,3), (0,2,3,1) and four identities. Take the first two fields as primary and backup twice, followed by seven pairs of distinct identities. Both starts reach record 2. Stay then sends both to 0. Return sends them to 3 and 0 according to their previous records. Even permutation columns can therefore erase a distinction under Stay. A Return transition that keeps only the current position cannot implement this second step for both histories.

## A targeted design and its limit

Under Stay set one column to identity and assign five distinct four-cycles to the rest. A step now always applies a known permutation once its ordered pair is specified. All primaries equal to the identity column use their backups. With the first page identity, any single substitution at one of these backups changes the answer pair. Distinct four-cycles have an even, nonidentity relative permutation and cannot agree on two distinct inputs. The common prefix preserves distinct starts and the common suffix preserves a difference. Six such orders covering each possible identity column detect every isolated backup substitution. A seventh with all six different four-cycles detects every isolated primary substitution.

This design still has an exact ambiguity. Repeat pair (0,1) four times or (2,3) four times, then (4,5) five times. Under Stay each repeated block composes a single four-cycle four times. The two lists agree for every order of this form. One legal separating page sets field 0 constantly to 2 and all other fields to identity. The final responses differ as (2,2) versus (0,1). This also explains why a perfect local recovery bound provides no full-list certificate.

## Conditional calculation

There are 30⁹ strings per law, requiring 44.16 bits to identify each exact assignment. Even an adaptive inquiry has at most 16 replies, so at least 12 informative orders would be necessary. This counts assignments. We have no proof of global behavioral injectivity or a universal recovery scheme at 16 or 32.

For each realized list and tape let kⱼ count compatible choices out of five when only backup j can change. These alternatives occur in the exact transcript class. The class size is at least 1 + Σ(kⱼ−1). Its reciprocal bounds optimal exact assignment accuracy from above under a uniform prior and known law, offset and primary list. Conditional entropy in bits is at least the expected sum of log₂ kⱼ by the entropy chain rule. The receipt divides this by 9 log₂ 5. The one-site quality ceilings reveal all other entries and use the most frequent fresh answer across the kⱼ choices. The unrestricted fresh vote is averaged over sites and fresh strata. A separate witness rate counts lists where at least one compatible replacement disagrees on either simulated four-page goal.

| Schedule | Stay recovery upper | Return recovery upper | Stay witness fraction | Return witness fraction |
|---|---:|---:|---:|---:|
| Arbitrary | .116 / .334 | .341 / .820 | .751 / .416 | .568 / .120 |
| Permutations | .642 / .958 | .838 / .984 | .189 / .016 | .100 / .008 |
| Identity and independent derangements | .748 / .998 | .551 / .915 | .152 / .001 | .326 / .048 |
| Identity and distinct four-cycles | 1 / 1 | .566 / .762 | 0 / 0 | .326 / .177 |

Entries use 14 / 30 paid pairs beyond the two openings, with the law already known. The receipt also includes 12 / 28. The first two schedules draw both pages independently. The last two set the first page to identity and cycle through the special field on the second page. Roots are uniform. The results come from 8,192 independent synthetic layouts, each with one fresh goal per stratum and no measured group keys. For all 800 normalized means the simultaneous 95% Hoeffding half-width is .02517. The estimates concern specific designs. They leave room for stronger adaptive investigations. Even on arbitrary orders the corresponding Stay quality ceiling estimates are .964 / .986, much less restrictive than the list bounds.

## Reproduction

Run from the evidence root on one CPU. The native calculation took about 2.5 CPU seconds. Tests compare candidate counts and modal votes against direct Python replay.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -fPIC -shared detour/review/alt_route.cpp -o /tmp/alt_route.so
ALT_ROUTE=/tmp/alt_route.so python -B -m unittest detour.review.test_route_math
python -B -m detour.review.route_certificate | cmp - detour/review/route_certificate.json
python -B -m detour.review.route_risk /tmp/alt_route.so | cmp - detour/review/route_risk.json
```
